"""Executable 8-family feature/BIPA sound-change engine, Diachronica cascade sampler, and `$CLASS_ID` compiler.

Supports:
- Pure deterministic rule application (``apply_rule_to_form``) usable both during
  forward simulation AND by the Identifiability Oracle's Open-Inventory Counterfactual
  Replay on arbitrary BIPA symbols in ``Sigma_cand``.
- All 8 ``RuleFamily`` categories and all structural sound-change mechanisms:
  1-to-1 substitution (``SUB``), deletion (``DEL`` + Goldsmith ``REDOCK``),
  epenthesis (``INS``), 2-to-1 coalescence (``COAL``), 1-to-2 breaking/diphthongization
  (``SPLIT``), metathesis (``META``), compensatory lengthening (``COMP_LEN`` + ``DEL``),
  progressive/regressive vowel harmony (``SUB``), and coda/onset tonogenesis &
  registrogenesis (``TRANSPHON``).
- Empirical Dirichlet family propensities, *Index Diachronica* exposure-normalized
  transition sampling, Martinet push-chains (``Y -> Z`` ordered before ``X -> Y``),
  Wedel functional-load merger damping, and hard PHOIBLE inventory homeostasis.
- Family-wide unscoped ``PhonemeClassFile`` (``phoneme-classes-v1``) compilation with
  valid ``$CLASS_ID`` / ``{a, b}`` DSL projections (zero ``!`` negation, zero ``__``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
import math
import re
from typing import Final, Literal

import numpy as np

from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    BIPA_INVENTORY,
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
    FeatureValue,
    FeatureVector,
    ToneLevel,
    apply_feature_delta,
    canonicalize_bipa_token,
    feature_vector_distance,
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
    is_known_bipa_segment,
    matches_feature_bundle,
    members_of_feature_bundle,
    nearest_bipa_segment,
    normalize_tone_targets,
    realize_tone_autosegment,
)
from conlang_cognate_generation.phonology.inventory import (
    PhonemeInventory,
    compute_functional_load,
    compute_functional_load_from_words,
)
from conlang_cognate_generation.phonology.prosody import (
    adjust_boundaries_for_kept_indices,
    apply_coda_tonogenesis_to_form,
    apply_onset_registrogenesis_to_form,
    build_stage1_tone_map,
    build_stage2_tone_map,
    initialize_system_wide_tones,
    resolve_floating_tones_on_deletion,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    slot_syllable_map,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.schemas.common import RuleFamily
from conlang_cognate_generation.schemas.config import ProsodyToneConfig, SimulationConfig
from conlang_cognate_generation.schemas.sidecars import (
    ChronologicalRuleTruth,
    PhonemeClassDefinition,
    PhonemeClassFile,
)
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    MorphRole,
    SegSlot,
    ToneAuto,
    WordForm,
)

SyllablePosition = Literal[
    "any",
    "onset",
    "nucleus",
    "coda",
    "word_initial",
    "word_final",
    "intervocalic",
    "stressed",
    "unstressed",
]

_ORDERED_RULE_FAMILIES: Final[tuple[RuleFamily, ...]] = tuple(RuleFamily)
_CLASS_ID_REF_RE: Final[re.Pattern[str]] = re.compile(r"\$([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*)")

# Pre-indexed feature bundle -> canonical standard natural class name for clean DSL projections.
_BUNDLE_TO_CLASS_ID: Final[dict[tuple[tuple[str, FeatureValue], ...], str]] = {
    tuple(sorted(bundle.items())): cls_id
    for cls_id, bundle in STANDARD_NATURAL_CLASSES.items()
}

# Precomputed vowel/consonant BIPA pools for constrained nearest-neighbor fallback.
_ALL_CONSONANTS: Final[tuple[str, ...]] = tuple(
    sym for sym in ALL_BIPA_SEGMENTS if BIPA_INVENTORY[sym]["syllabic"] == "-"
)
_ALL_VOWELS: Final[tuple[str, ...]] = tuple(
    sym for sym in ALL_BIPA_SEGMENTS if BIPA_INVENTORY[sym]["syllabic"] == "+"
)

# Morph head priority for 2-to-1 coalescence across affix boundaries.
_MORPH_HEAD_PRIORITY: Final[dict[MorphRole, int]] = {
    MorphRole.ROOT: 3,
    MorphRole.COMPOUND_STEM: 2,
    MorphRole.INFIX: 1,
    MorphRole.PREFIX: 0,
    MorphRole.SUFFIX: 0,
    MorphRole.REDUPLICANT: 0,
}


class RuleOperation(StrEnum):
    """Exact mechanical operation executed by an ``ExecutableSoundRule``."""

    SUBSTITUTE = "substitute"
    DELETE = "delete"
    EPENTHESIS = "epenthesis"
    COALESCE = "coalesce"
    SPLIT = "split"
    METATHESIS = "metathesis"
    COMPENSATORY_LENGTHENING = "compensatory_lengthening"
    VOWEL_HARMONY = "vowel_harmony"
    TONOGENESIS_CODA = "tonogenesis_coda"
    REGISTROGENESIS_ONSET = "registrogenesis_onset"


@dataclass(frozen=True, slots=True)
class ExecutableSoundRule:
    """Pure, deterministic sound-change rule supporting simulation and counterfactual replay."""

    rule_id: str
    rule_family: RuleFamily
    operation: RuleOperation
    target_predicate: dict[str, FeatureValue]
    feature_delta: dict[str, FeatureValue] = field(default_factory=dict)
    left_context_predicate: dict[str, FeatureValue] = field(default_factory=dict)
    right_context_predicate: dict[str, FeatureValue] = field(default_factory=dict)
    syllable_position: SyllablePosition = "any"
    target_symbols: tuple[str, ...] = ()
    explicit_mapping: dict[str, str] = field(default_factory=dict)
    second_target_predicate: dict[str, FeatureValue] = field(default_factory=dict)
    second_target_symbols: tuple[str, ...] = ()
    insert_symbol: str | None = None
    insert_side: Literal["before", "after"] = "after"
    split_outputs: tuple[str, str] | None = None
    harmony_feature: Literal["back", "round", "tense"] | None = None
    harmony_direction: Literal["progressive", "regressive"] = "progressive"
    aspirate_devoiced: bool = False
    allow_nearest_fallback: bool = True
    respect_compound_boundary: bool = True
    description: str | None = None

    def __post_init__(self) -> None:
        if not self.rule_id or not self.rule_id.strip():
            raise ValueError("rule_id must be non-empty")
        for pred_name, pred in (
            ("target_predicate", self.target_predicate),
            ("feature_delta", self.feature_delta),
            ("left_context_predicate", self.left_context_predicate),
            ("right_context_predicate", self.right_context_predicate),
            ("second_target_predicate", self.second_target_predicate),
        ):
            for feat, val in pred.items():
                if feat not in FEATURE_NAMES:
                    raise ValueError(f"Unknown feature {feat!r} in {pred_name}")
                if val not in ("+", "-", "0"):
                    raise ValueError(f"Invalid ternary feature value {val!r} for {feat!r}")
        if self.target_symbols:
            object.__setattr__(
                self,
                "target_symbols",
                tuple(_fast_canon(s) for s in self.target_symbols),
            )
        if self.second_target_symbols:
            object.__setattr__(
                self,
                "second_target_symbols",
                tuple(_fast_canon(s) for s in self.second_target_symbols),
            )
        if self.explicit_mapping:
            object.__setattr__(
                self,
                "explicit_mapping",
                {
                    _fast_canon(k): _fast_canon(v)
                    for k, v in self.explicit_mapping.items()
                },
            )
        if self.insert_symbol is not None:
            object.__setattr__(self, "insert_symbol", _fast_canon(self.insert_symbol))
        if self.split_outputs is not None:
            object.__setattr__(
                self,
                "split_outputs",
                (
                    _fast_canon(self.split_outputs[0]),
                    _fast_canon(self.split_outputs[1]),
                ),
            )


# ---------------------------------------------------------------------------
# Internal Helpers: Prosodic Domains, Context Checking & Feature Resolution
# ---------------------------------------------------------------------------


def _compound_cuts(form: WordForm, respect_compound_boundary: bool) -> set[int]:
    """Return slot indices immediately followed by an opaque ``+`` compound boundary."""
    if not respect_compound_boundary:
        return set()
    return {b.after_slot_index for b in form.boundaries if b.symbol == "+"}


def _domain_bounds_for_index(idx: int, n_slots: int, cuts: set[int]) -> tuple[int, int]:
    """Return inclusive-start, exclusive-end ``(start, end)`` of prosodic word containing ``idx``."""
    start = 0
    for c in sorted(cuts):
        if c < idx:
            start = c + 1
        else:
            break
    end = n_slots
    for c in sorted(cuts):
        if c >= idx:
            end = c + 1
            break
    return start, end


def _fast_fv(symbol: str) -> FeatureVector:
    fv = BIPA_INVENTORY.get(symbol)
    return fv if fv is not None else get_feature_vector(symbol)


def _fast_canon(symbol: str) -> str:
    return symbol if symbol in BIPA_INVENTORY else canonicalize_bipa_token(symbol)


def _fast_matches(symbol: str, bundle: Mapping[str, FeatureValue]) -> bool:
    return _fast_fv(symbol).matches(bundle)


def _matches_target(
    symbol: str,
    predicate: Mapping[str, FeatureValue],
    explicit_symbols: tuple[str, ...],
) -> bool:
    canon = _fast_canon(symbol)
    if explicit_symbols and canon not in explicit_symbols:
        return False
    if predicate and not _fast_fv(canon).matches(predicate):
        return False
    return True


def _prosodic_domain_ids(form: WordForm) -> tuple[int, ...]:
    """Return 0-based `+`-delimited prosodic-word domain index for each slot in ``form``."""
    compound_cuts = {b.after_slot_index for b in form.boundaries if b.symbol == "+"}
    dom_ids: list[int] = []
    cur = 0
    for idx in range(len(form.slots)):
        dom_ids.append(cur)
        if idx in compound_cuts:
            cur += 1
    return tuple(dom_ids)


def _matches_context_and_position(
    form: WordForm,
    idx: int,
    rule: ExecutableSoundRule,
    syl_map: Mapping[str, tuple[object, str]],
    cuts: set[int],
    *,
    span_len: int = 1,
) -> bool:
    """Verify left/right segmental predicates and ``syllable_position`` at ``slots[idx : idx + span_len]``."""
    n = len(form.slots)
    start, end = _domain_bounds_for_index(idx, n, cuts)
    if idx + span_len > end:
        return False
    slot = form.slots[idx]
    left_slot = form.slots[idx - 1] if idx > start else None
    right_idx = idx + span_len
    right_slot = form.slots[right_idx] if right_idx < end else None

    if rule.left_context_predicate:
        if left_slot is None or not _fast_matches(left_slot.symbol, rule.left_context_predicate):
            return False

    if rule.right_context_predicate:
        if right_slot is None or not _fast_matches(right_slot.symbol, rule.right_context_predicate):
            return False

    pos = rule.syllable_position
    if pos == "any":
        return True
    if pos == "word_initial":
        return idx == start
    if pos == "word_final":
        return (idx + span_len) == end
    if pos == "intervocalic":
        return (
            left_slot is not None
            and right_slot is not None
            and _fast_fv(left_slot.symbol)["syllabic"] == "+"
            and _fast_fv(right_slot.symbol)["syllabic"] == "+"
        )

    syl_entry = syl_map.get(slot.slot_id)
    if syl_entry is None:
        return False
    syl_obj, role = syl_entry
    if pos in ("onset", "nucleus", "coda"):
        return role == pos
    if pos == "stressed":
        return bool(getattr(syl_obj, "stressed", False))
    if pos == "unstressed":
        return not bool(getattr(syl_obj, "stressed", False))
    return False


def _resolve_substitute_symbol(symbol: str, rule: ExecutableSoundRule) -> str | None:
    """Deterministically resolve the target BIPA symbol for 1-to-1 substitution."""
    canon = _fast_canon(symbol)
    if canon in rule.explicit_mapping:
        return rule.explicit_mapping[canon]
    if not rule.feature_delta:
        return None
    exact = apply_feature_delta(canon, rule.feature_delta, allow_nearest_fallback=False)
    if exact is not None:
        return exact
    if not rule.allow_nearest_fallback:
        return None
    fv = _fast_fv(canon)
    updated = fv.with_updates(rule.feature_delta)
    # Constrain nearest fallback to preserve syllabic polarity unless syllabic was changed.
    pool = _ALL_VOWELS if updated["syllabic"] == "+" else _ALL_CONSONANTS
    return nearest_bipa_segment(updated, candidates=pool)


def _fresh_slot_id(base: str, used: set[str]) -> str:
    candidate = base
    k = 1
    while candidate in used:
        candidate = f"{base}_{k}"
        k += 1
    used.add(candidate)
    return candidate


def _choose_head_morph_id(form: WordForm, left_slot: SegSlot, right_slot: SegSlot) -> str:
    if left_slot.morph_id == right_slot.morph_id:
        return left_slot.morph_id
    role_by_id = {m.morph_id: m.role for m in form.morphs}
    p_left = _MORPH_HEAD_PRIORITY.get(role_by_id.get(left_slot.morph_id, MorphRole.SUFFIX), 0)
    p_right = _MORPH_HEAD_PRIORITY.get(role_by_id.get(right_slot.morph_id, MorphRole.SUFFIX), 0)
    return right_slot.morph_id if p_right > p_left else left_slot.morph_id


def _rebuild_boundaries_from_slot_mapping(
    boundaries: Sequence[BoundarySlot],
    old_to_new_indices: Mapping[int, Sequence[int]],
    new_len: int,
    *,
    new_slots: Sequence[SegSlot] | None = None,
) -> tuple[BoundarySlot, ...]:
    """Re-anchor surviving boundaries given a mapping from each old slot index to new slot index(es).

    Prioritizes opaque ``+`` over transparent ``-`` on collision and updates
    ``left_morph_id`` / ``right_morph_id`` from ``new_slots`` when supplied.
    """
    if not boundaries or new_len <= 1:
        return ()
    grouped: dict[int, list[BoundarySlot]] = {}
    for b in sorted(boundaries, key=lambda x: x.after_slot_index):
        left_new: list[int] = []
        right_new: list[int] = []
        for old_i, new_is in old_to_new_indices.items():
            if old_i <= b.after_slot_index:
                left_new.extend(new_is)
            else:
                right_new.extend(new_is)
        # Drop boundary if left or right side became empty or if a coalesced slot spans both sides.
        if not left_new or not right_new:
            continue
        max_left = max(left_new)
        min_right = min(right_new)
        if max_left >= min_right:
            continue
        if 0 <= max_left < new_len - 1:
            grouped.setdefault(max_left, []).append(b)

    rebuilt: list[BoundarySlot] = []
    for max_left in sorted(grouped):
        colliding = grouped[max_left]
        chosen = next((b for b in colliding if b.symbol == "+"), colliding[0])
        if new_slots is not None:
            left_mid = new_slots[max_left].morph_id
            right_mid = new_slots[max_left + 1].morph_id
        else:
            left_mid = colliding[0].left_morph_id
            right_mid = colliding[-1].right_morph_id
        if left_mid == right_mid:
            continue
        rebuilt.append(
            chosen.model_copy(
                update={
                    "after_slot_index": max_left,
                    "left_morph_id": left_mid,
                    "right_morph_id": right_mid,
                }
            )
        )
    return tuple(rebuilt)


# ---------------------------------------------------------------------------
# Pure Deterministic Rule Execution (`apply_rule_to_form`)
# ---------------------------------------------------------------------------


def apply_rule_to_form(
    form: WordForm,
    rule: ExecutableSoundRule,
    *,
    grammar: SyllabificationGrammar | None = None,
    prosody_cfg: ProsodyToneConfig | None = None,
    tone_map: dict[str, str] | None = None,
    skip_exception: bool = False,
    branch_id: str = "branch",
    event_id: str | None = None,
    target_form_id: str | None = None,
    _skip_pre_syllabify: bool = False,
    _skip_post_syllabify: bool = False,
) -> tuple[WordForm, tuple[DerivationEdge, ...], bool]:
    """Apply ``rule`` deterministically to ``form`` without global state.

    Returns ``(updated_form, derivation_edges, changed)``.
    Safe for both forward simulation and Identifiability Oracle Open-Inventory
    Counterfactual Replay on arbitrary canonical BIPA segments in ``Sigma_cand``.
    """
    if skip_exception:
        return form, (), False

    gram = grammar if grammar is not None else SyllabificationGrammar()
    p_cfg = prosody_cfg if prosody_cfg is not None else ProsodyToneConfig()
    ev_id = event_id or f"ev_{rule.rule_id}"
    tgt_form_id = target_form_id or form.form_id

    # Always operate on up-to-date derived syllables (unless dry-run already validated them).
    base_form = (
        form
        if (_skip_pre_syllabify and form.syllables)
        else syllabify_word(form, grammar=gram, stress_system=p_cfg.stress_system)
    )
    tmap = tone_map if tone_map is not None else {}

    # --- Dispatch Tonogenesis / Registrogenesis directly to prosody engine ---
    if rule.operation is RuleOperation.TONOGENESIS_CODA:
        effective_tmap = dict(build_stage1_tone_map(p_cfg))
        effective_tmap.update(tmap)
        return apply_coda_tonogenesis_to_form(
            base_form,
            tone_map=effective_tmap,
            prosody_cfg=p_cfg,
            grammar=gram,
            branch_id=branch_id,
            event_id=ev_id,
            target_form_id=tgt_form_id,
        )

    if rule.operation is RuleOperation.REGISTROGENESIS_ONSET:
        base_cats = list(dict.fromkeys(
            (t.tone_category[:-1] if (t.tone_category and len(t.tone_category) >= 2 and t.tone_category[-1] in ("1", "2")) else (t.tone_category or "A"))
            for t in base_form.tones
        )) or ["A"]
        effective_tmap = dict(build_stage2_tone_map(base_cats, p_cfg))
        effective_tmap.update(tmap)
        return apply_onset_registrogenesis_to_form(
            base_form,
            tone_map=effective_tmap,
            prosody_cfg=p_cfg,
            grammar=gram,
            aspirate_devoiced=rule.aspirate_devoiced,
            branch_id=branch_id,
            event_id=ev_id,
            target_form_id=tgt_form_id,
        )

    slots = list(base_form.slots)
    n_slots = len(slots)
    cuts = _compound_cuts(base_form, rule.respect_compound_boundary)
    syl_map = slot_syllable_map(base_form)
    used_slot_ids = {s.slot_id for s in slots}
    edges: list[DerivationEdge] = []
    edge_idx = 0

    def next_edge_id() -> str:
        nonlocal edge_idx
        eid = f"{ev_id}_e{edge_idx:04d}"
        edge_idx += 1
        return eid

    # --- 1. SUBSTITUTE (1-to-1) ---
    if rule.operation is RuleOperation.SUBSTITUTE:
        new_slots = list(slots)
        dom_ids = _prosodic_domain_ids(base_form)
        domain_vowels: dict[int, int] = {}
        for i, s in enumerate(slots):
            d = dom_ids[i]
            domain_vowels[d] = domain_vowels.get(d, 0) + (
                1 if _fast_fv(s.symbol)["syllabic"] == "+" else 0
            )
        devocalized_ids: set[str] = set()
        vocalized_any = False
        changed = False
        for idx, slot in enumerate(slots):
            if not _matches_target(slot.symbol, rule.target_predicate, rule.target_symbols):
                continue
            if not _matches_context_and_position(base_form, idx, rule, syl_map, cuts):
                continue
            new_sym = _resolve_substitute_symbol(slot.symbol, rule)
            if new_sym is None or new_sym == slot.symbol:
                continue
            old_is_v = _fast_fv(slot.symbol)["syllabic"] == "+"
            new_is_v = _fast_fv(new_sym)["syllabic"] == "+"
            dom = dom_ids[idx]
            # Never devocalize the sole remaining vowel nucleus of any `+`-delimited prosodic-word domain.
            if old_is_v and not new_is_v and domain_vowels.get(dom, 0) <= 1:
                continue
            if old_is_v and not new_is_v:
                domain_vowels[dom] = domain_vowels.get(dom, 0) - 1
                devocalized_ids.add(slot.slot_id)
            elif not old_is_v and new_is_v:
                domain_vowels[dom] = domain_vowels.get(dom, 0) + 1
                vocalized_any = True
            new_slots[idx] = slot.model_copy(update={"symbol": new_sym})
            changed = True
            edges.append(
                DerivationEdge(
                    edge_id=next_edge_id(),
                    branch_id=branch_id,
                    event_id=ev_id,
                    tag=EdgeTag.SUB,
                    source_form_id=form.form_id,
                    target_form_id=tgt_form_id,
                    source_slot_ids=(slot.slot_id,),
                    target_slot_ids=(slot.slot_id,),
                    note=f"{slot.symbol} > {new_sym}",
                )
            )
        if not changed:
            return base_form, (), False
        new_tones = base_form.tones
        if devocalized_ids and base_form.tones and any(
            t.docked_nucleus_slot_id in devocalized_ids for t in base_form.tones
        ):
            new_tones, redock_edges = resolve_floating_tones_on_deletion(
                slots_before=slots,
                surviving_slots=new_slots,
                deleted_slot_ids=devocalized_ids,
                existing_tones=base_form.tones,
                prosody_cfg=p_cfg,
                tone_map=tmap,
                boundaries_before=base_form.boundaries,
                respect_compound_boundary=True,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
            )
            edges.extend(redock_edges)
        updated = base_form.model_copy(
            update={"form_id": tgt_form_id, "slots": tuple(new_slots), "tones": new_tones}
        )
        if not _skip_post_syllabify:
            updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
            if vocalized_any and base_form.tones:
                updated = initialize_system_wide_tones(
                    updated,
                    tone_map=tmap,
                    prosody_cfg=p_cfg,
                    grammar=gram,
                )
        return updated, tuple(edges), True

    # --- 2. VOWEL_HARMONY (word-level progressive/regressive vowel assimilation) ---
    if rule.operation is RuleOperation.VOWEL_HARMONY:
        h_feat = rule.harmony_feature or "back"
        new_slots = list(slots)
        changed = False

        # Process each prosodic word independently (do not harmonize across `+`).
        cut_sorted = sorted(cuts)
        domain_starts = [0] + [c + 1 for c in cut_sorted if c + 1 < n_slots]
        domain_ends = [c + 1 for c in cut_sorted if c + 1 < n_slots] + [n_slots]

        for d_start, d_end in zip(domain_starts, domain_ends, strict=True):
            vowel_indices = [
                i
                for i in range(d_start, d_end)
                if _fast_fv(slots[i].symbol)["syllabic"] == "+"
            ]
            if len(vowel_indices) < 2:
                continue
            trigger_idx = vowel_indices[0] if rule.harmony_direction == "progressive" else vowel_indices[-1]
            trigger_val = _fast_fv(slots[trigger_idx].symbol)[h_feat]
            if trigger_val not in ("+", "-"):
                continue

            for v_idx in vowel_indices:
                if v_idx == trigger_idx:
                    continue
                slot = slots[v_idx]
                if rule.target_predicate and not _fast_matches(slot.symbol, rule.target_predicate):
                    continue
                if _fast_fv(slot.symbol)[h_feat] == trigger_val:
                    continue
                target_sym = apply_feature_delta(
                    slot.symbol,
                    {h_feat: trigger_val},
                    allow_nearest_fallback=False,
                )
                if target_sym is None and rule.allow_nearest_fallback:
                    fv_target = _fast_fv(slot.symbol).with_updates({h_feat: trigger_val})
                    target_sym = nearest_bipa_segment(fv_target, candidates=_ALL_VOWELS)
                if target_sym is None or target_sym == slot.symbol:
                    continue
                new_slots[v_idx] = slot.model_copy(update={"symbol": target_sym})
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.SUB,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(slot.slot_id,),
                        target_slot_ids=(slot.slot_id,),
                        note=f"vowel harmony [{trigger_val}{h_feat}]: {slot.symbol} > {target_sym}",
                    )
                )

        if not changed:
            return base_form, (), False
        updated = base_form.model_copy(update={"form_id": tgt_form_id, "slots": tuple(new_slots)})
        if not _skip_post_syllabify:
            updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        return updated, tuple(edges), True

    # --- 3. DELETE (1-to-0 + Goldsmith REDOCK if a toned vowel is deleted) ---
    if rule.operation is RuleOperation.DELETE:
        dom_ids = _prosodic_domain_ids(base_form)
        domain_slots: dict[int, int] = {}
        domain_vowels: dict[int, int] = {}
        for i, s in enumerate(slots):
            d = dom_ids[i]
            domain_slots[d] = domain_slots.get(d, 0) + 1
            domain_vowels[d] = domain_vowels.get(d, 0) + (
                1 if _fast_fv(s.symbol)["syllabic"] == "+" else 0
            )
        deleted_ids: set[str] = set()

        for idx, slot in enumerate(slots):
            if not _matches_target(slot.symbol, rule.target_predicate, rule.target_symbols):
                continue
            if not _matches_context_and_position(base_form, idx, rule, syl_map, cuts):
                continue
            is_vowel = _fast_fv(slot.symbol)["syllabic"] == "+"
            dom = dom_ids[idx]
            # Never delete the sole segment or sole vowel of any `+`-delimited prosodic-word domain.
            if domain_slots.get(dom, 0) <= 1:
                continue
            if is_vowel and domain_vowels.get(dom, 0) <= 1:
                continue
            deleted_ids.add(slot.slot_id)
            domain_slots[dom] -= 1
            if is_vowel:
                domain_vowels[dom] -= 1
            edges.append(
                DerivationEdge(
                    edge_id=next_edge_id(),
                    branch_id=branch_id,
                    event_id=ev_id,
                    tag=EdgeTag.DEL,
                    source_form_id=form.form_id,
                    target_form_id=tgt_form_id,
                    source_slot_ids=(slot.slot_id,),
                    target_slot_ids=(),
                    note=f"{slot.symbol} > Ø",
                )
            )

        if not deleted_ids:
            return base_form, (), False

        kept_slots = tuple(s for s in slots if s.slot_id not in deleted_ids)
        kept_old_indices = [i for i, s in enumerate(slots) if s.slot_id not in deleted_ids]
        new_boundaries = adjust_boundaries_for_kept_indices(
            base_form.boundaries, kept_old_indices, kept_slots=kept_slots
        )

        new_tones, redock_edges = resolve_floating_tones_on_deletion(
            slots_before=slots,
            surviving_slots=kept_slots,
            deleted_slot_ids=deleted_ids,
            existing_tones=base_form.tones,
            prosody_cfg=p_cfg,
            tone_map=tmap,
            boundaries_before=base_form.boundaries,
            respect_compound_boundary=True,
            branch_id=branch_id,
            event_id=ev_id,
            source_form_id=form.form_id,
            target_form_id=tgt_form_id,
            edge_counter_start=edge_idx,
        )
        edges.extend(redock_edges)

        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": kept_slots,
                "boundaries": new_boundaries,
                "tones": new_tones,
            }
        )
        if not _skip_post_syllabify:
            updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        return updated, tuple(edges), True

    # --- 4. EPENTHESIS (0-to-1) ---
    if rule.operation is RuleOperation.EPENTHESIS:
        if rule.insert_symbol is None:
            return base_form, (), False
        ins_sym = rule.insert_symbol
        new_slots_list: list[SegSlot] = []
        old_to_new: dict[int, list[int]] = {}
        changed = False

        for idx, slot in enumerate(slots):
            matched = (
                _matches_target(slot.symbol, rule.target_predicate, rule.target_symbols)
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts)
            )
            if matched and rule.insert_side == "before":
                ins_id = _fresh_slot_id(f"{slot.slot_id}_ins", used_slot_ids)
                ins_slot = SegSlot(
                    slot_id=ins_id,
                    symbol=ins_sym,
                    morph_id=slot.morph_id,
                    origin_etymon_id=slot.origin_etymon_id,
                    is_borrowed=slot.is_borrowed,
                )
                ins_pos = len(new_slots_list)
                new_slots_list.append(ins_slot)
                orig_pos = len(new_slots_list)
                new_slots_list.append(slot)
                old_to_new[idx] = [ins_pos, orig_pos]
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.INS,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(),
                        target_slot_ids=(ins_id,),
                        note=f"Ø > {ins_sym} before {slot.symbol}",
                    )
                )
            elif matched and rule.insert_side == "after":
                orig_pos = len(new_slots_list)
                new_slots_list.append(slot)
                ins_id = _fresh_slot_id(f"{slot.slot_id}_ins", used_slot_ids)
                ins_slot = SegSlot(
                    slot_id=ins_id,
                    symbol=ins_sym,
                    morph_id=slot.morph_id,
                    origin_etymon_id=slot.origin_etymon_id,
                    is_borrowed=slot.is_borrowed,
                )
                ins_pos = len(new_slots_list)
                new_slots_list.append(ins_slot)
                old_to_new[idx] = [orig_pos, ins_pos]
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.INS,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(),
                        target_slot_ids=(ins_id,),
                        note=f"Ø > {ins_sym} after {slot.symbol}",
                    )
                )
            else:
                old_to_new[idx] = [len(new_slots_list)]
                new_slots_list.append(slot)

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )
        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        # Preserve Patch P3.4 if epenthesis introduced a new syllable in a tonal word.
        if base_form.tones and get_feature_vector(ins_sym)["syllabic"] == "+":
            updated = initialize_system_wide_tones(
                updated,
                tone_map=tmap,
                prosody_cfg=p_cfg,
                grammar=gram,
            )
        return updated, tuple(edges), True

    # --- 5. COALESCE (2-to-1) ---
    if rule.operation is RuleOperation.COALESCE:
        new_slots_list = []
        old_to_new = {}
        dom_ids = _prosodic_domain_ids(base_form)
        domain_vowels = {}
        for i, s in enumerate(slots):
            d = dom_ids[i]
            domain_vowels[d] = domain_vowels.get(d, 0) + (
                1 if _fast_fv(s.symbol)["syllabic"] == "+" else 0
            )
        coalesced_pairs: list[tuple[int, str, str, SegSlot, bool]] = []
        changed = False
        idx = 0

        while idx < n_slots:
            if (
                idx + 1 < n_slots
                and idx not in cuts
                and _matches_target(slots[idx].symbol, rule.target_predicate, rule.target_symbols)
                and _matches_target(
                    slots[idx + 1].symbol,
                    rule.second_target_predicate,
                    rule.second_target_symbols,
                )
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts, span_len=2)
            ):
                s_left = slots[idx]
                s_right = slots[idx + 1]
                pair_key = f"{s_left.symbol}+{s_right.symbol}"
                coal_sym: str | None = rule.explicit_mapping.get(pair_key)
                if coal_sym is None:
                    coal_sym = _resolve_substitute_symbol(s_left.symbol, rule)
                if coal_sym is None and rule.insert_symbol is not None:
                    coal_sym = rule.insert_symbol

                if coal_sym is not None:
                    left_is_v = _fast_fv(s_left.symbol)["syllabic"] == "+"
                    right_is_v = _fast_fv(s_right.symbol)["syllabic"] == "+"
                    coal_is_v = _fast_fv(coal_sym)["syllabic"] == "+"
                    removed_v = (1 if left_is_v else 0) + (1 if right_is_v else 0)
                    added_v = 1 if coal_is_v else 0
                    d_left = dom_ids[idx]
                    d_right = dom_ids[idx + 1]
                    if d_left == d_right:
                        dom_v_before = domain_vowels.get(d_left, 0)
                        dom_ok = (
                            (dom_v_before - removed_v + added_v >= 1)
                            if dom_v_before >= 1
                            else (removed_v == 0)
                        )
                    else:
                        dom_v_before = domain_vowels.get(d_left, 0) + domain_vowels.get(d_right, 0)
                        dom_ok = (
                            (dom_v_before - removed_v + added_v >= 1)
                            if dom_v_before >= 1
                            else (removed_v == 0)
                        )
                    if dom_ok:
                        if d_left == d_right:
                            domain_vowels[d_left] = domain_vowels.get(d_left, 0) - removed_v + added_v
                        else:
                            domain_vowels[d_left] = (
                                domain_vowels.get(d_left, 0)
                                + domain_vowels.get(d_right, 0)
                                - removed_v
                                + added_v
                            )
                            domain_vowels[d_right] = 0
                        owner_morph = _choose_head_morph_id(base_form, s_left, s_right)
                        new_id = _fresh_slot_id(f"{s_left.slot_id}_coal", used_slot_ids)
                        new_slot = SegSlot(
                            slot_id=new_id,
                            symbol=coal_sym,
                            morph_id=owner_morph,
                            origin_etymon_id=s_left.origin_etymon_id or s_right.origin_etymon_id,
                            is_borrowed=s_left.is_borrowed and s_right.is_borrowed,
                        )
                        pos = len(new_slots_list)
                        new_slots_list.append(new_slot)
                        old_to_new[idx] = [pos]
                        old_to_new[idx + 1] = [pos]
                        coalesced_pairs.append((idx, s_left.slot_id, s_right.slot_id, new_slot, coal_is_v))
                        changed = True
                        edges.append(
                            DerivationEdge(
                                edge_id=next_edge_id(),
                                branch_id=branch_id,
                                event_id=ev_id,
                                tag=EdgeTag.COAL,
                                source_form_id=form.form_id,
                                target_form_id=tgt_form_id,
                                source_slot_ids=(s_left.slot_id, s_right.slot_id),
                                target_slot_ids=(new_id,),
                                note=f"{s_left.symbol} + {s_right.symbol} > {coal_sym}",
                            )
                        )
                        idx += 2
                        continue

            old_to_new[idx] = [len(new_slots_list)]
            new_slots_list.append(slots[idx])
            idx += 1

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )

        # Resolve tones on coalesced slots:
        # - V+V -> V: merge both vowels' tone targets in temporal order and emit REDOCK.
        # - V+C -> C: never dock a tone onto a consonant; float via resolve_floating_tones_on_deletion.
        max_t = p_cfg.max_targets_per_tbu
        working_tones_by_slot: dict[str, ToneAuto] = {
            t.docked_nucleus_slot_id: t
            for t in base_form.tones
            if t.docked_nucleus_slot_id is not None
        }
        unattached_tones = [t for t in base_form.tones if t.docked_nucleus_slot_id is None]
        ref_slots_before = list(slots)
        consonant_coal_deleted_ids: set[str] = set()

        for pair_idx, left_id, right_id, new_slot, coal_is_v in coalesced_pairs:
            t_left = working_tones_by_slot.pop(left_id, None)
            t_right = working_tones_by_slot.pop(right_id, None)
            if coal_is_v:
                ref_slots_before[pair_idx] = new_slot
                if t_left is not None and t_right is not None:
                    norm_targets = normalize_tone_targets(
                        t_left.targets + t_right.targets,
                        max_targets=max_t,
                    )
                    seq_key = "".join(norm_targets)
                    if seq_key in tmap and is_chao_tone_token(tmap[seq_key]) and len(tmap[seq_key]) <= max_t:
                        new_chao = tmap[seq_key]
                    else:
                        new_chao = realize_tone_autosegment(norm_targets, max_targets=max_t)
                    contour_changed = (
                        norm_targets != t_left.targets or new_chao != t_left.surface_chao
                    )
                    new_cat = "REDOCKED" if contour_changed else (t_left.tone_category or "REDOCKED")
                    working_tones_by_slot[new_slot.slot_id] = t_left.model_copy(
                        update={
                            "docked_nucleus_slot_id": new_slot.slot_id,
                            "targets": norm_targets,
                            "surface_chao": new_chao,
                            "tone_category": new_cat,
                        }
                    )
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=ev_id,
                            tag=EdgeTag.REDOCK,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(right_id,),
                            target_slot_ids=(new_slot.slot_id,),
                            source_tone_ids=(t_right.tone_id,),
                            target_tone_ids=(t_left.tone_id,),
                            note=f"coalesced tone merge {t_left.tone_id} + {t_right.tone_id} -> {new_chao}",
                        )
                    )
                elif t_left is not None:
                    working_tones_by_slot[new_slot.slot_id] = t_left.model_copy(
                        update={"docked_nucleus_slot_id": new_slot.slot_id}
                    )
                elif t_right is not None:
                    working_tones_by_slot[new_slot.slot_id] = t_right.model_copy(
                        update={"docked_nucleus_slot_id": new_slot.slot_id}
                    )
            else:
                if t_left is not None:
                    working_tones_by_slot[left_id] = t_left
                    consonant_coal_deleted_ids.add(left_id)
                if t_right is not None:
                    working_tones_by_slot[right_id] = t_right
                    consonant_coal_deleted_ids.add(right_id)

        if consonant_coal_deleted_ids:
            final_tones, redock_edges = resolve_floating_tones_on_deletion(
                slots_before=ref_slots_before,
                surviving_slots=new_slots_list,
                deleted_slot_ids=consonant_coal_deleted_ids,
                existing_tones=list(working_tones_by_slot.values()) + unattached_tones,
                prosody_cfg=p_cfg,
                tone_map=tmap,
                boundaries_before=base_form.boundaries,
                respect_compound_boundary=True,
                branch_id=branch_id,
                event_id=ev_id,
                source_form_id=form.form_id,
                target_form_id=tgt_form_id,
                edge_counter_start=edge_idx,
            )
            edges.extend(redock_edges)
        else:
            final_tones = tuple(
                [working_tones_by_slot[s.slot_id] for s in new_slots_list if s.slot_id in working_tones_by_slot]
                + unattached_tones
            )

        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
                "tones": final_tones,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        return updated, tuple(edges), True

    # --- 6. SPLIT (1-to-2 breaking / diphthongization) ---
    if rule.operation is RuleOperation.SPLIT:
        new_slots_list = []
        old_to_new = {}
        tone_rebind: dict[str, str] = {}
        changed = False

        for idx, slot in enumerate(slots):
            if (
                _matches_target(slot.symbol, rule.target_predicate, rule.target_symbols)
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts)
            ):
                out_pair: tuple[str, str] | None = rule.split_outputs
                if out_pair is None:
                    # Feature-derived breaking: e.g. long vowel -> short vowel + glide/vowel, or palatalized Cʲ -> C + j.
                    fv = get_feature_vector(slot.symbol)
                    if fv["syllabic"] == "+":
                        short_v = apply_feature_delta(slot.symbol, {"long": "-"}, allow_nearest_fallback=True) or slot.symbol
                        if fv["back"] == "-":
                            out_pair = ("i", short_v) if short_v != "i" else ("i", "e")
                        elif fv["back"] == "+":
                            out_pair = ("u", short_v) if short_v != "u" else ("u", "o")
                        else:
                            out_pair = (short_v, "ə")
                    elif rule.insert_symbol is not None:
                        base_c = _resolve_substitute_symbol(slot.symbol, rule) or slot.symbol
                        out_pair = (base_c, rule.insert_symbol)

                if out_pair is not None:
                    id1 = _fresh_slot_id(f"{slot.slot_id}_a", used_slot_ids)
                    id2 = _fresh_slot_id(f"{slot.slot_id}_b", used_slot_ids)
                    s1 = SegSlot(
                        slot_id=id1,
                        symbol=out_pair[0],
                        morph_id=slot.morph_id,
                        origin_etymon_id=slot.origin_etymon_id,
                        is_borrowed=slot.is_borrowed,
                    )
                    s2 = SegSlot(
                        slot_id=id2,
                        symbol=out_pair[1],
                        morph_id=slot.morph_id,
                        origin_etymon_id=slot.origin_etymon_id,
                        is_borrowed=slot.is_borrowed,
                    )
                    p1 = len(new_slots_list)
                    new_slots_list.append(s1)
                    p2 = len(new_slots_list)
                    new_slots_list.append(s2)
                    old_to_new[idx] = [p1, p2]
                    # Keep any docked tone on the primary syllabic output.
                    if get_feature_vector(out_pair[0])["syllabic"] == "+":
                        tone_rebind[slot.slot_id] = id1
                    elif get_feature_vector(out_pair[1])["syllabic"] == "+":
                        tone_rebind[slot.slot_id] = id2
                    else:
                        tone_rebind[slot.slot_id] = id1
                    changed = True
                    edges.append(
                        DerivationEdge(
                            edge_id=next_edge_id(),
                            branch_id=branch_id,
                            event_id=ev_id,
                            tag=EdgeTag.SPLIT,
                            source_form_id=form.form_id,
                            target_form_id=tgt_form_id,
                            source_slot_ids=(slot.slot_id,),
                            target_slot_ids=(id1, id2),
                            note=f"{slot.symbol} > {out_pair[0]} {out_pair[1]}",
                        )
                    )
                    continue

            old_to_new[idx] = [len(new_slots_list)]
            new_slots_list.append(slot)

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )
        new_tones_list = tuple(
            t.model_copy(update={"docked_nucleus_slot_id": tone_rebind[t.docked_nucleus_slot_id]})
            if t.docked_nucleus_slot_id in tone_rebind
            else t
            for t in base_form.tones
        )
        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
                "tones": new_tones_list,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        if base_form.tones:
            updated = initialize_system_wide_tones(
                updated,
                tone_map=tmap,
                prosody_cfg=p_cfg,
                grammar=gram,
            )
        return updated, tuple(edges), True

    # --- 7. METATHESIS (2-to-2 within same morpheme) ---
    if rule.operation is RuleOperation.METATHESIS:
        new_slots = list(slots)
        changed = False
        idx = 0
        while idx + 1 < n_slots:
            if (
                idx not in cuts
                and slots[idx].morph_id == slots[idx + 1].morph_id
                and _matches_target(slots[idx].symbol, rule.target_predicate, rule.target_symbols)
                and _matches_target(
                    slots[idx + 1].symbol,
                    rule.second_target_predicate,
                    rule.second_target_symbols,
                )
                and _matches_context_and_position(base_form, idx, rule, syl_map, cuts, span_len=2)
            ):
                s_a = slots[idx]
                s_b = slots[idx + 1]
                new_slots[idx] = s_b
                new_slots[idx + 1] = s_a
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=ev_id,
                        tag=EdgeTag.META,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(s_a.slot_id, s_b.slot_id),
                        target_slot_ids=(s_b.slot_id, s_a.slot_id),
                        note=f"metathesis {s_a.symbol} {s_b.symbol} > {s_b.symbol} {s_a.symbol}",
                    )
                )
                idx += 2
                continue
            idx += 1

        if not changed:
            return base_form, (), False
        updated = base_form.model_copy(update={"form_id": tgt_form_id, "slots": tuple(new_slots)})
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        return updated, tuple(edges), True

    # --- 8. COMPENSATORY_LENGTHENING (V C > Vː Ø, emitting COMP_LEN + DEL) ---
    if rule.operation is RuleOperation.COMPENSATORY_LENGTHENING:
        new_slots_list = []
        old_to_new = {}
        changed = False
        idx = 0

        while idx < n_slots:
            if (
                idx + 1 < n_slots
                and idx not in cuts
                and _matches_target(slots[idx].symbol, rule.target_predicate, rule.target_symbols)
                and _matches_target(
                    slots[idx + 1].symbol,
                    rule.second_target_predicate,
                    rule.second_target_symbols,
                )
            ):
                v_slot = slots[idx]
                c_slot = slots[idx + 1]
                # Ensure C is in coda (or word-final / pre-consonantal) if syllable_position asks for coda.
                c_ok = True
                if rule.syllable_position != "any":
                    c_ok = _matches_context_and_position(base_form, idx + 1, rule, syl_map, cuts)
                else:
                    # Default compensatory lengthening triggers on coda C (final or followed by C).
                    _, d_end = _domain_bounds_for_index(idx + 1, n_slots, cuts)
                    c_ok = (idx + 2 == d_end) or (
                        idx + 2 < d_end and get_feature_vector(slots[idx + 2].symbol)["syllabic"] == "-"
                    )

                if c_ok:
                    delta = rule.feature_delta or {"long": "+"}
                    v_long = apply_feature_delta(v_slot.symbol, delta, allow_nearest_fallback=False)
                    if v_long is None and rule.allow_nearest_fallback:
                        fv_v = get_feature_vector(v_slot.symbol).with_updates(delta)
                        v_long = nearest_bipa_segment(fv_v, candidates=_ALL_VOWELS)
                    if v_long is not None:
                        pos = len(new_slots_list)
                        new_v_slot = v_slot.model_copy(update={"symbol": v_long})
                        new_slots_list.append(new_v_slot)
                        old_to_new[idx] = [pos]
                        old_to_new[idx + 1] = []
                        changed = True
                        edges.append(
                            DerivationEdge(
                                edge_id=next_edge_id(),
                                branch_id=branch_id,
                                event_id=ev_id,
                                tag=EdgeTag.COMP_LEN,
                                source_form_id=form.form_id,
                                target_form_id=tgt_form_id,
                                source_slot_ids=(v_slot.slot_id, c_slot.slot_id),
                                target_slot_ids=(new_v_slot.slot_id,),
                                note=f"{v_slot.symbol} {c_slot.symbol} > {v_long}",
                            )
                        )
                        edges.append(
                            DerivationEdge(
                                edge_id=next_edge_id(),
                                branch_id=branch_id,
                                event_id=ev_id,
                                tag=EdgeTag.DEL,
                                source_form_id=form.form_id,
                                target_form_id=tgt_form_id,
                                source_slot_ids=(c_slot.slot_id,),
                                target_slot_ids=(),
                                note=f"coda {c_slot.symbol} lost with compensatory lengthening",
                            )
                        )
                        idx += 2
                        continue

            old_to_new[idx] = [len(new_slots_list)]
            new_slots_list.append(slots[idx])
            idx += 1

        if not changed:
            return base_form, (), False

        new_boundaries = _rebuild_boundaries_from_slot_mapping(
            base_form.boundaries, old_to_new, len(new_slots_list), new_slots=new_slots_list
        )
        updated = base_form.model_copy(
            update={
                "form_id": tgt_form_id,
                "slots": tuple(new_slots_list),
                "boundaries": new_boundaries,
            }
        )
        updated = syllabify_word(updated, grammar=gram, stress_system=p_cfg.stress_system)
        return updated, tuple(edges), True

    raise ValueError(f"Unsupported RuleOperation: {rule.operation!r}")


# ---------------------------------------------------------------------------
# Family Dirichlet Propensities & Empirical Cascade Sampler
# ---------------------------------------------------------------------------


def sample_family_rule_propensities(
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
) -> dict[RuleFamily, float]:
    """Draw a per-family 8-dimensional rule-family propensity vector from ``Dirichlet(scale * alpha_0)``."""
    base_alpha = config.phonology.rule_family_alpha or priors.diachronica.dirichlet_rule_family.alpha_0
    scale = float(config.phonology.dirichlet_concentration)

    alpha_vec = np.array(
        [max(1e-3, scale * float(base_alpha.get(fam, 1.0))) for fam in _ORDERED_RULE_FAMILIES],
        dtype=float,
    )
    # Boost prosody_tonogenesis alpha proportionally if preset strongly favors tonogenesis.
    if config.phonology.rule_family_alpha is None:
        tono_boost = max(
            float(config.prosody_tone.tonogenesis_probability),
            float(config.prosody_tone.registrogenesis_probability),
        )
        t_idx = _ORDERED_RULE_FAMILIES.index(RuleFamily.PROSODY_TONOGENESIS)
        alpha_vec[t_idx] = max(0.05, alpha_vec[t_idx] * (0.3 + 4.5 * tono_boost))

    drawn = rng.dirichlet(alpha_vec)
    return {fam: float(prob) for fam, prob in zip(_ORDERED_RULE_FAMILIES, drawn, strict=True)}


def _classify_transition_family(src: str, dst: str) -> RuleFamily:
    """Classify a canonical BIPA transition ``src -> dst`` into one of the 8 ``RuleFamily`` kinds."""
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    if fv_s["syllabic"] == "+" and fv_d["syllabic"] == "+":
        return RuleFamily.VOWEL_SHIFT
    if fv_s["syllabic"] == "-" and fv_d["syllabic"] == "-":
        # Palatalization: gains palatal/postalveolar/high-front secondary articulation
        if (
            (fv_s["back"] != "-" and fv_d["back"] == "-" and fv_d["high"] == "+")
            or (fv_s["anterior"] == "+" and fv_d["anterior"] == "-")
            or (fv_s["dorsal"] == "+" and fv_s["back"] == "+" and fv_d["back"] in ("-", "0"))
            or (fv_s["delayed_release"] == "-" and fv_d["delayed_release"] == "+" and fv_d["anterior"] == "-")
        ):
            return RuleFamily.PALATALIZATION
        # Lenition: voicing, spirantization, debuccalization, sonorization, degemination
        if (
            (fv_s["voice"] == "-" and fv_d["voice"] == "+")
            or (fv_s["continuant"] == "-" and fv_d["continuant"] == "+")
            or (fv_s["sonorant"] == "-" and fv_d["sonorant"] == "+")
            or (fv_s["long"] == "+" and fv_d["long"] == "-")
            or (fv_s["consonantal"] == "+" and fv_d["consonantal"] == "-")
            or (fv_s["spread_glottis"] == "+" and fv_d["spread_glottis"] == "-")
        ):
            return RuleFamily.LENITION
        # Fortition: devoicing, occlusivization, aspiration, gemination, affrication
        if (
            (fv_s["continuant"] == "+" and fv_d["continuant"] == "-")
            or (fv_s["sonorant"] == "+" and fv_d["sonorant"] == "-")
            or (fv_s["voice"] == "+" and fv_d["voice"] == "-")
            or (fv_s["spread_glottis"] == "-" and fv_d["spread_glottis"] == "+")
            or (fv_s["long"] == "-" and fv_d["long"] == "+")
            or (fv_s["delayed_release"] == "-" and fv_d["delayed_release"] == "+")
        ):
            return RuleFamily.FORTITION
        return RuleFamily.ASSIMILATION
    return RuleFamily.MERGER_SPLIT


def _feature_delta_between(src: str, dst: str) -> dict[str, FeatureValue]:
    fv_s = _fast_fv(src)
    fv_d = _fast_fv(dst)
    return {
        name: fv_d[name]
        for name in FEATURE_NAMES
        if fv_s[name] != fv_d[name]
    }


def _minimal_predicate_for_symbol(symbol: str) -> dict[str, FeatureValue]:
    """Return a concise natural feature predicate identifying ``symbol``."""
    fv = _fast_fv(symbol)
    if fv["syllabic"] == "+":
        keys = ("syllabic", "high", "low", "back", "round", "tense", "long", "nasal")
    else:
        keys = (
            "syllabic",
            "consonantal",
            "sonorant",
            "continuant",
            "delayed_release",
            "nasal",
            "lateral",
            "voice",
            "spread_glottis",
            "constricted_glottis",
            "labial",
            "coronal",
            "anterior",
            "dorsal",
            "high",
            "back",
            "round",
            "long",
        )
    return {k: fv[k] for k in keys if fv[k] != "0" or k in ("syllabic", "back", "high", "low")}


def _template_to_context(
    template: str,
) -> tuple[dict[str, FeatureValue], dict[str, FeatureValue], SyllablePosition]:
    """Convert an Index Diachronica conditioning template into ``(left_pred, right_pred, syl_pos)``."""
    if template == "V_V":
        return ({"syllabic": "+"}, {"syllabic": "+"}, "intervocalic")
    if template == "_#":
        return ({}, {}, "word_final")
    if template == "#_":
        return ({}, {}, "word_initial")
    if template == "_[+front]":
        return ({}, {"syllabic": "+", "back": "-"}, "any")
    if template == "_[+back]":
        return ({}, {"syllabic": "+", "back": "+"}, "any")
    if template == "_N":
        return ({}, {"syllabic": "-", "nasal": "+"}, "any")
    if template == "_C":
        return ({}, {"syllabic": "-"}, "any")
    if template == "_V":
        return ({}, {"syllabic": "+"}, "any")
    if template == "C_":
        return ({"syllabic": "-"}, {}, "any")
    if template == "V_":
        return ({"syllabic": "+"}, {}, "any")
    if template == "coda":
        return ({}, {}, "coda")
    if template == "onset":
        return ({}, {}, "onset")
    if template == "stressed":
        return ({}, {}, "stressed")
    if template == "unstressed":
        return ({}, {}, "unstressed")
    return ({}, {}, "any")


def _sample_conditioning_template(
    family: RuleFamily,
    priors: BundledPriors,
    rng: np.random.Generator,
    *,
    force_conditioned: bool = False,
) -> str:
    """Sample a conditioning template from ``priors.diachronica.conditioning_template_by_family``."""
    fam_templates = priors.diachronica.conditioning_template_by_family.get(family.value, {})
    supported = {
        "unconditioned",
        "V_V",
        "_#",
        "#_",
        "_[+front]",
        "_[+back]",
        "_N",
        "_C",
        "_V",
        "C_",
        "V_",
        "coda",
        "onset",
        "stressed",
        "unstressed",
    }
    items: list[tuple[str, float]] = []
    for tmpl, prob in sorted(fam_templates.items()):
        if tmpl not in supported:
            continue
        if force_conditioned and tmpl == "unconditioned":
            continue
        items.append((tmpl, float(prob)))
    if not items:
        return "V_V" if force_conditioned else "unconditioned"
    weights = np.array([w for _, w in items], dtype=float)
    probs = weights / weights.sum()
    return items[int(rng.choice(len(items), p=probs))][0]


def _check_homeostasis_and_activity(
    rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    config: SimulationConfig,
    grammar: SyllabificationGrammar,
    *,
    pre_c: frozenset[str] | None = None,
    pre_v: frozenset[str] | None = None,
) -> tuple[bool, int, int, int]:
    """Simulate ``rule`` on ``forms`` to verify PHOIBLE homeostasis and count affected forms.

    Returns ``(passes_homeostasis, affected_forms, new_c_count, new_v_count)``.
    """
    p_cfg = config.phonology
    min_c = p_cfg.homeostasis_min_consonants
    min_v = p_cfg.homeostasis_min_vowels
    max_inv = p_cfg.homeostasis_max_inventory

    if not forms:
        cur_c = len(inventory.consonants)
        cur_v = len(inventory.vowels)
        if rule.operation is RuleOperation.DELETE:
            is_v = rule.target_predicate.get("syllabic") == "+"
            if is_v and cur_v <= min_v:
                return False, 0, cur_c, cur_v
            if not is_v and cur_c <= min_c:
                return False, 0, cur_c, cur_v
        return True, 1, cur_c, cur_v

    if pre_c is None or pre_v is None:
        p_c: set[str] = set()
        p_v: set[str] = set()
        for f in forms:
            for s in f.slots:
                sym = _fast_canon(s.symbol)
                if _fast_fv(sym)["syllabic"] == "+":
                    p_v.add(sym)
                else:
                    p_c.add(sym)
        pre_c_set = frozenset(p_c)
        pre_v_set = frozenset(p_v)
    else:
        pre_c_set = pre_c
        pre_v_set = pre_v

    affected = 0
    post_c: set[str] = set()
    post_v: set[str] = set()
    tmap = inventory.copy_tone_map()

    for form in forms:
        new_form, _, changed = apply_rule_to_form(
            form,
            rule,
            grammar=grammar,
            prosody_cfg=config.prosody_tone,
            tone_map=tmap,
            _skip_pre_syllabify=bool(form.syllables),
            _skip_post_syllabify=True,
        )
        if changed:
            affected += 1
        for slot in new_form.slots:
            sym = _fast_canon(slot.symbol)
            if _fast_fv(sym)["syllabic"] == "+":
                post_v.add(sym)
            else:
                post_c.add(sym)

    unattested_c = inventory.consonant_set - pre_c_set
    unattested_v = inventory.vowel_set - pre_v_set
    eff_c = len(post_c | unattested_c)
    eff_v = len(post_v | unattested_v)
    eff_tot = eff_c + eff_v

    if eff_c < min_c or (len(post_c) < len(pre_c_set) and len(post_c) < min_c):
        return False, affected, eff_c, eff_v
    if eff_v < min_v or (len(post_v) < len(pre_v_set) and len(post_v) < min_v):
        return False, affected, eff_c, eff_v
    if eff_tot > max_inv and eff_tot > inventory.size:
        return False, affected, eff_c, eff_v

    return True, affected, eff_c, eff_v


def _build_candidates_for_family(
    family: RuleFamily,
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
    rule_id_prefix: str,
    *,
    need_c_expansion: bool,
    need_v_expansion: bool,
    near_max_inv: bool,
    mean_word_len: float,
) -> list[tuple[ExecutableSoundRule, float]]:
    """Build weighted candidate ``ExecutableSoundRule``s for ``family``."""
    candidates: list[tuple[ExecutableSoundRule, float]] = []
    attested = {_fast_canon(s.symbol) for f in forms for s in f.slots} if forms else inventory.segment_set
    live_c = sorted(inventory.consonant_set & attested) or list(inventory.consonants)
    live_v = sorted(inventory.vowel_set & attested) or list(inventory.vowels)
    transitions = priors.diachronica.segment_transitions
    wedel_k = float(config.phonology.wedel_functional_load_strength)
    cand_seq = 0

    def next_rid() -> str:
        nonlocal cand_seq
        rid = f"{rule_id_prefix}_c{cand_seq:03d}"
        cand_seq += 1
        return rid

    # Cache functional-load queries within this sampling step using pre-extracted unique word tuples.
    unique_words: list[tuple[str, ...]] = list(
        dict.fromkeys(tuple(_fast_canon(s.symbol) for s in f.slots) for f in forms)
    )
    fl_cache: dict[tuple[str, str], float] = {}

    def merger_weight_multiplier(src: str, dst: str, is_conditioned: bool) -> float:
        if dst not in inventory.segment_set:
            # Novel phoneme creation (split or shift into empty slot).
            if near_max_inv:
                return 0.15
            return 1.6 if (need_c_expansion or need_v_expansion) else 1.25
        # Merger into existing phoneme: apply Wedel functional-load damping.
        pair_key = (src, dst) if src <= dst else (dst, src)
        if pair_key not in fl_cache:
            fl_cache[pair_key] = compute_functional_load_from_words(pair_key, unique_words)
        fl = fl_cache[pair_key]
        if is_conditioned:
            return math.exp(-wedel_k * 2.2 * fl)
        if need_c_expansion and _fast_fv(src)["syllabic"] == "-":
            return 0.0
        if need_v_expansion and _fast_fv(src)["syllabic"] == "+":
            return 0.0
        return math.exp(-wedel_k * 4.0 * fl)

    # --- Special Family: PROSODY_TONOGENESIS ---
    if family is RuleFamily.PROSODY_TONOGENESIS:
        if not inventory.is_tonal and inventory.has_laryngeal_codas:
            candidates.append(
                (
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.PROSODY_TONOGENESIS,
                        operation=RuleOperation.TONOGENESIS_CODA,
                        target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "-"},
                        syllable_position="coda",
                        description="Stage-1 Haudricourt coda laryngeal tonogenesis",
                    ),
                    3.0,
                )
            )
        if inventory.has_voiced_stops:
            asp = bool(rng.random() < 0.35)
            candidates.append(
                (
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.PROSODY_TONOGENESIS,
                        operation=RuleOperation.REGISTROGENESIS_ONSET,
                        target_predicate={"syllabic": "-", "sonorant": "-", "voice": "+"},
                        feature_delta={"voice": "-", "spread_glottis": "+"} if asp else {"voice": "-"},
                        syllable_position="onset",
                        aspirate_devoiced=asp,
                        description="Stage-2 Gedney onset voicing register split",
                    ),
                    2.5 if inventory.is_tonal else 1.8,
                )
            )
        if candidates:
            return candidates
        # Fallback if neither laryngeals nor voiced stops remain.
        family = RuleFamily.VOWEL_SHIFT

    # --- Special Family: DELETION_EPENTHESIS ---
    if family is RuleFamily.DELETION_EPENTHESIS:
        # 1. Compensatory lengthening V C > Vː Ø (preserves/expands vowel inventory!).
        coda_triggers = [c for c in ("h", "ʔ", "s", "n", "r", "l") if c in live_c]
        if coda_triggers and not near_max_inv:
            trig = coda_triggers[int(rng.integers(0, len(coda_triggers)))]
            candidates.append(
                (
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.DELETION_EPENTHESIS,
                        operation=RuleOperation.COMPENSATORY_LENGTHENING,
                        target_predicate={"syllabic": "+", "long": "-"},
                        feature_delta={"long": "+"},
                        second_target_predicate=_minimal_predicate_for_symbol(trig),
                        second_target_symbols=(trig,),
                        syllable_position="coda",
                        description=f"Compensatory lengthening before lost coda {trig}",
                    ),
                    2.2 if need_v_expansion else 1.4,
                )
            )

        # 2. Epenthesis (favored when words are short or inventory needs expansion).
        ep_pool = [
            (canonicalize_bipa_token(sym), float(info.get("prob", 0.05)))
            for sym, info in sorted(priors.diachronica.epenthesis_segments.items())
            if is_known_bipa_segment(sym)
        ]
        if ep_pool:
            # Pick 2 candidate epenthesis rules (prothesis or cluster/hiatus breaking).
            ep_w = np.array([w for _, w in ep_pool], dtype=float)
            ep_p = ep_w / ep_w.sum()
            for _ in range(2):
                ins_sym = ep_pool[int(rng.choice(len(ep_pool), p=ep_p))][0]
                is_ins_v = get_feature_vector(ins_sym)["syllabic"] == "+"
                if is_ins_v:
                    # Break CC cluster with vowel epenthesis
                    candidates.append(
                        (
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.EPENTHESIS,
                                target_predicate={"syllabic": "-"},
                                right_context_predicate={"syllabic": "-"},
                                insert_symbol=ins_sym,
                                insert_side="after",
                                description=f"Anaptyctic vowel {ins_sym} breaking CC cluster",
                            ),
                            2.5 if mean_word_len < 3.2 else 1.1,
                        )
                    )
                else:
                    # Glide/glottal hiatus breaker V _ V or word-initial prothesis
                    candidates.append(
                        (
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.EPENTHESIS,
                                target_predicate={"syllabic": "+"},
                                right_context_predicate={"syllabic": "+"},
                                insert_symbol=ins_sym,
                                insert_side="after",
                                description=f"Hiatus-breaking epenthesis of {ins_sym}",
                            ),
                            1.4 if mean_word_len < 3.2 else 0.9,
                        )
                    )

        # 3. Conditioned deletion (only when words are long enough and inventory above floor).
        if mean_word_len >= 2.8:
            del_probs = priors.diachronica.deletion_segments
            for seg in live_c:
                if need_c_expansion:
                    continue
                d_entry = del_probs.get(seg)
                w = float(d_entry["prob"]) if d_entry is not None else 0.005
                pos: SyllablePosition = "word_final" if rng.random() < 0.65 else "coda"
                candidates.append(
                    (
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.DELETION_EPENTHESIS,
                            operation=RuleOperation.DELETE,
                            target_predicate=_minimal_predicate_for_symbol(seg),
                            target_symbols=(seg,),
                            syllable_position=pos,
                            description=f"Loss of {seg} in {pos} position",
                        ),
                        w * 8.0,
                    )
                )
            if not need_v_expansion:
                for v_seg in live_v:
                    d_entry = del_probs.get(v_seg)
                    w = float(d_entry["prob"]) if d_entry is not None else 0.004
                    candidates.append(
                        (
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.DELETION_EPENTHESIS,
                                operation=RuleOperation.DELETE,
                                target_predicate=_minimal_predicate_for_symbol(v_seg),
                                target_symbols=(v_seg,),
                                syllable_position="unstressed",
                                description=f"Unstressed syncope/apocope of {v_seg}",
                            ),
                            w * 4.0,
                        )
                    )
        if candidates:
            return candidates

    # --- Empirical Diachronica Segment Transitions matched to `family` ---
    pool_segs = live_v if family is RuleFamily.VOWEL_SHIFT else (live_c + live_v if family is RuleFamily.MERGER_SPLIT else live_c)
    for src in pool_segs:
        seg_trans = transitions.get(src, {})
        src_syl = _fast_fv(src)["syllabic"]
        for dst, entry in seg_trans.items():
            if dst == src or dst not in BIPA_INVENTORY:
                continue
            # Keep vowel<->consonant glide shifts gated to hiatus/vowel-adjacent rules rather than unconditioned.
            if BIPA_INVENTORY[dst]["syllabic"] != src_syl:
                continue
            trans_fam = _classify_transition_family(src, dst)
            if family not in (trans_fam, RuleFamily.MERGER_SPLIT):
                # Allow ASSIMILATION to accept place/voicing/nasal transitions.
                if not (family is RuleFamily.ASSIMILATION and trans_fam in (RuleFamily.LENITION, RuleFamily.FORTITION, RuleFamily.ASSIMILATION)):
                    continue

            force_cond = (
                (need_c_expansion and get_feature_vector(src)["syllabic"] == "-")
                or (need_v_expansion and get_feature_vector(src)["syllabic"] == "+")
                or (family is RuleFamily.MERGER_SPLIT and dst not in inventory.segment_set)
            )
            tmpl = _sample_conditioning_template(family, priors, rng, force_conditioned=force_cond)
            left_p, right_p, syl_pos = _template_to_context(tmpl)
            is_cond = bool(left_p or right_p or syl_pos != "any")

            mult = merger_weight_multiplier(src, dst, is_cond)
            if mult <= 0.0:
                continue

            base_w = max(1e-4, float(entry.exposure_normalized_weight)) * mult
            candidates.append(
                (
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=family,
                        operation=RuleOperation.SUBSTITUTE,
                        target_predicate=_minimal_predicate_for_symbol(src),
                        feature_delta=_feature_delta_between(src, dst),
                        left_context_predicate=left_p,
                        right_context_predicate=right_p,
                        syllable_position=syl_pos,
                        target_symbols=(src,),
                        explicit_mapping={src: dst},
                        description=f"{src} > {dst} ({tmpl})",
                    ),
                    base_w,
                )
            )

    # --- Feature-Algebraic & Structural Rules per Family ---
    if family is RuleFamily.LENITION:
        # Intervocalic voiceless stop voicing & voiced stop spirantization
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.LENITION,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
                    feature_delta={"voice": "+"},
                    left_context_predicate={"syllabic": "+"},
                    right_context_predicate={"syllabic": "+"},
                    syllable_position="intervocalic",
                    description="Intervocalic voicing of voiceless stops",
                ),
                0.35 if need_c_expansion else 0.18,
            )
        )
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.LENITION,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICED_STOP"]),
                    feature_delta={"continuant": "+", "delayed_release": "0"},
                    left_context_predicate={"syllabic": "+"},
                    right_context_predicate={"syllabic": "+"},
                    syllable_position="intervocalic",
                    description="Intervocalic spirantization of voiced stops",
                ),
                0.30 if need_c_expansion else 0.16,
            )
        )

    elif family is RuleFamily.PALATALIZATION:
        # Dorsal/coronal palatalization before front vowels + C + j > Cʲ coalescence
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.PALATALIZATION,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate={"syllabic": "-", "sonorant": "-", "dorsal": "+", "back": "+"},
                    feature_delta={"back": "0"},
                    right_context_predicate={"syllabic": "+", "back": "-"},
                    description="Velar palatalization before front vowels",
                ),
                0.35,
            )
        )
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.PALATALIZATION,
                    operation=RuleOperation.COALESCE,
                    target_predicate={"syllabic": "-", "coronal": "+", "anterior": "+"},
                    feature_delta={"high": "+", "back": "-"},
                    second_target_predicate={"syllabic": "-", "consonantal": "-", "sonorant": "+", "back": "-"},
                    second_target_symbols=("j",),
                    description="Coronal + j palatal coalescence",
                ),
                0.28,
            )
        )

    elif family is RuleFamily.ASSIMILATION:
        # Vowel harmony ([±back] or [±round]), vowel nasalization before N, or cluster metathesis
        h_feat: Literal["back", "round", "tense"] = "back" if rng.random() < 0.65 else "round"
        h_dir: Literal["progressive", "regressive"] = "progressive" if rng.random() < 0.7 else "regressive"
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.ASSIMILATION,
                    operation=RuleOperation.VOWEL_HARMONY,
                    target_predicate={"syllabic": "+"},
                    harmony_feature=h_feat,
                    harmony_direction=h_dir,
                    description=f"{h_dir.capitalize()} [{h_feat}] vowel harmony",
                ),
                0.35,
            )
        )
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.ASSIMILATION,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate={"syllabic": "+", "nasal": "-"},
                    feature_delta={"nasal": "+"},
                    right_context_predicate={"syllabic": "-", "nasal": "+"},
                    description="Regressive vowel nasalization before nasal consonant",
                ),
                0.35 if need_v_expansion else 0.18,
            )
        )
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.ASSIMILATION,
                    operation=RuleOperation.METATHESIS,
                    target_predicate={"syllabic": "-", "sonorant": "-", "continuant": "-"},
                    second_target_predicate={"syllabic": "-", "sonorant": "+", "consonantal": "+", "nasal": "-"},
                    description="Stop-liquid adjacent metathesis",
                ),
                0.12,
            )
        )

    elif family is RuleFamily.VOWEL_SHIFT:
        # Vowel umlaut / fronting before front vowel, unstressed raising, or long-vowel breaking (SPLIT)
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.VOWEL_SHIFT,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate={"syllabic": "+", "back": "+", "low": "-"},
                    feature_delta={"back": "-"},
                    right_context_predicate={"syllabic": "-"},
                    description="Back-vowel fronting",
                ),
                0.22 if need_v_expansion else 0.10,
            )
        )
        long_vs = [v for v in live_v if get_feature_vector(v)["long"] == "+"]
        if long_vs:
            lv = long_vs[int(rng.integers(0, len(long_vs)))]
            candidates.append(
                (
                    ExecutableSoundRule(
                        rule_id=next_rid(),
                        rule_family=RuleFamily.VOWEL_SHIFT,
                        operation=RuleOperation.SPLIT,
                        target_predicate=_minimal_predicate_for_symbol(lv),
                        target_symbols=(lv,),
                        syllable_position="stressed",
                        description=f"Stressed diphthongization/breaking of {lv}",
                    ),
                    0.22,
                )
            )
        # Conditioned vowel lengthening in stressed open/general syllable when vowels are low
        if need_v_expansion:
            short_vs = [v for v in live_v if get_feature_vector(v)["long"] == "-"]
            if short_vs:
                sv = short_vs[int(rng.integers(0, len(short_vs)))]
                candidates.append(
                    (
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.VOWEL_SHIFT,
                            operation=RuleOperation.SUBSTITUTE,
                            target_predicate=_minimal_predicate_for_symbol(sv),
                            feature_delta={"long": "+"},
                            target_symbols=(sv,),
                            syllable_position="stressed",
                            description=f"Stressed lengthening of {sv}",
                        ),
                        0.45,
                    )
                )

    elif family is RuleFamily.FORTITION:
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.FORTITION,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate=dict(STANDARD_NATURAL_CLASSES["VOICELESS_STOP"]),
                    feature_delta={"spread_glottis": "+"},
                    syllable_position="word_initial",
                    description="Word-initial aspiration of voiceless stops",
                ),
                0.35 if need_c_expansion else 0.16,
            )
        )
        candidates.append(
            (
                ExecutableSoundRule(
                    rule_id=next_rid(),
                    rule_family=RuleFamily.FORTITION,
                    operation=RuleOperation.SUBSTITUTE,
                    target_predicate=dict(STANDARD_NATURAL_CLASSES["FRICATIVE"]),
                    feature_delta={"continuant": "-", "delayed_release": "-"},
                    syllable_position="word_initial",
                    description="Word-initial fortition of fricatives to stops",
                ),
                0.18,
            )
        )

    elif family is RuleFamily.MERGER_SPLIT:
        # Conditioned allophonic split (novel phoneme creation) or breaking
        for seg in live_c[:6]:
            fv = get_feature_vector(seg)
            if fv["sonorant"] == "-" and fv["continuant"] == "-" and fv["spread_glottis"] == "-":
                asp = apply_feature_delta(seg, {"spread_glottis": "+"}, allow_nearest_fallback=False)
                if asp is not None and asp not in inventory.segment_set:
                    candidates.append(
                        (
                            ExecutableSoundRule(
                                rule_id=next_rid(),
                                rule_family=RuleFamily.MERGER_SPLIT,
                                operation=RuleOperation.SUBSTITUTE,
                                target_predicate=_minimal_predicate_for_symbol(seg),
                                feature_delta={"spread_glottis": "+"},
                                target_symbols=(seg,),
                                explicit_mapping={seg: asp},
                                syllable_position="word_initial",
                                description=f"Conditioned split {seg} > {asp} / #_",
                            ),
                            0.35,
                        )
                    )
        # 1-to-2 breaking of a palatalized/labialized consonant or vowel
        mod_c = [c for c in live_c if get_feature_vector(c)["round"] == "+" and c not in ("w", "ɥ")]
        if mod_c:
            mc = mod_c[0]
            base_c = apply_feature_delta(mc, {"round": "-"}, allow_nearest_fallback=False)
            if base_c is not None:
                candidates.append(
                    (
                        ExecutableSoundRule(
                            rule_id=next_rid(),
                            rule_family=RuleFamily.MERGER_SPLIT,
                            operation=RuleOperation.SPLIT,
                            target_predicate=_minimal_predicate_for_symbol(mc),
                            target_symbols=(mc,),
                            split_outputs=(base_c, "w"),
                            description=f"Labialized consonant breaking {mc} > {base_c} w",
                        ),
                        0.25,
                    )
                )

    return candidates


def _build_martinet_push_chain_escape(
    incoming_rule: ExecutableSoundRule,
    inventory: PhonemeInventory,
    priors: BundledPriors,
    rng: np.random.Generator,
    rule_id: str,
) -> ExecutableSoundRule | None:
    """If ``incoming_rule`` maps ``X -> Y`` with ``Y`` already in ``inventory``, propose ``Y -> Z`` first."""
    if incoming_rule.operation is not RuleOperation.SUBSTITUTE:
        return None
    if len(incoming_rule.explicit_mapping) != 1:
        return None
    src, dst = next(iter(incoming_rule.explicit_mapping.items()))
    if dst not in inventory.segment_set:
        return None

    # Find an escape transition Y -> Z preferring Z NOT already in inventory (avoids merger!).
    seg_trans = priors.diachronica.segment_transitions.get(dst, {})
    same_syllabic = get_feature_vector(dst)["syllabic"]
    escapes: list[tuple[str, float]] = []
    for cand_z, entry in seg_trans.items():
        if cand_z in (src, dst) or not is_known_bipa_segment(cand_z):
            continue
        if get_feature_vector(cand_z)["syllabic"] != same_syllabic:
            continue
        novel_bonus = 3.5 if cand_z not in inventory.segment_set else 0.4
        escapes.append((cand_z, max(1e-4, float(entry.exposure_normalized_weight)) * novel_bonus))

    chosen_z: str | None = None
    if escapes:
        weights = np.array([w for _, w in escapes], dtype=float)
        probs = weights / weights.sum()
        chosen_z = escapes[int(rng.choice(len(escapes), p=probs))][0]
    else:
        # Feature-algebraic push in the same direction (e.g. b -> β or p -> f or e -> i).
        pushed = apply_feature_delta(dst, incoming_rule.feature_delta, allow_nearest_fallback=False)
        if pushed is not None and pushed not in (src, dst):
            chosen_z = pushed

    if chosen_z is None:
        return None

    return ExecutableSoundRule(
        rule_id=rule_id,
        rule_family=incoming_rule.rule_family,
        operation=RuleOperation.SUBSTITUTE,
        target_predicate=_minimal_predicate_for_symbol(dst),
        feature_delta=_feature_delta_between(dst, chosen_z),
        left_context_predicate=dict(incoming_rule.left_context_predicate),
        right_context_predicate=dict(incoming_rule.right_context_predicate),
        syllable_position=incoming_rule.syllable_position,
        target_symbols=(dst,),
        explicit_mapping={dst: chosen_z},
        description=f"Martinet push-chain escape {dst} > {chosen_z} (preceding {src} > {dst})",
    )


def sample_next_sound_rule(
    inventory: PhonemeInventory,
    forms: Sequence[WordForm],
    family_propensities: Mapping[RuleFamily, float],
    config: SimulationConfig,
    priors: BundledPriors,
    rng: np.random.Generator,
    *,
    prev_rule_family: RuleFamily | None = None,
    rule_index: int = 0,
    branch_id: str = "branch",
    grammar: SyllabificationGrammar | None = None,
) -> tuple[ExecutableSoundRule, ...]:
    """Sample the next 1 sound-change rule (or 2 ordered push-chain rules ``(Y->Z, X->Y)``).

    Integrates:
    - Per-family Dirichlet propensities + *Index Diachronica* cascade step-ordering matrix,
    - Exposure-normalized canonical BIPA transition weights + feature-algebraic fallbacks,
    - Wedel functional-load merger damping,
    - Hard PHOIBLE inventory homeostasis (zero consonant/vowel collapse), and
    - Martinet push-chain triggering at ``config.phonology.chain_shift_probability``.
    """
    gram = grammar if grammar is not None else SyllabificationGrammar()
    p_cfg = config.phonology
    min_c = p_cfg.homeostasis_min_consonants
    min_v = p_cfg.homeostasis_min_vowels
    max_inv = p_cfg.homeostasis_max_inventory

    need_c_expansion = len(inventory.consonants) <= min_c + 2
    need_v_expansion = len(inventory.vowels) <= min_v + 1
    near_max_inv = inventory.size >= max_inv - 2
    mean_word_len = (
        float(np.mean([len(f.slots) for f in forms]))
        if forms
        else 5.0
    )

    # 1. Compute rule-family distribution blending Dirichlet theta_fam & Markov cascade transition matrix.
    cstm = priors.diachronica.cascade_step_transition_matrix
    if prev_rule_family is None:
        markov_row = cstm.get("initial_family_probs", {})
    else:
        markov_row = cstm.get("transitions", {}).get(prev_rule_family.value, {})

    fam_weights: list[float] = []
    for fam in _ORDERED_RULE_FAMILIES:
        theta_f = max(1e-4, float(family_propensities.get(fam, 0.125)))
        markov_f = max(1e-4, float(markov_row.get(fam.value, 0.125)))
        w = 0.65 * theta_f + 0.35 * markov_f
        if fam is RuleFamily.PROSODY_TONOGENESIS:
            if (
                config.prosody_tone.tonogenesis_probability <= 0.0
                and config.prosody_tone.registrogenesis_probability <= 0.0
                and not inventory.is_tonal
            ):
                w = 0.0
            elif not inventory.has_laryngeal_codas and not inventory.has_voiced_stops:
                w = 0.0
        if fam is RuleFamily.DELETION_EPENTHESIS and (need_c_expansion or need_v_expansion) and mean_word_len < 3.0:
            w *= 0.5
        if fam in (RuleFamily.PALATALIZATION, RuleFamily.MERGER_SPLIT, RuleFamily.FORTITION) and need_c_expansion:
            w *= 1.8
        if fam in (RuleFamily.VOWEL_SHIFT, RuleFamily.ASSIMILATION) and need_v_expansion:
            w *= 1.8
        fam_weights.append(w)

    fam_arr = np.array(fam_weights, dtype=float)
    if fam_arr.sum() <= 0.0:
        fam_arr = np.ones(len(_ORDERED_RULE_FAMILIES), dtype=float)
    fam_probs = fam_arr / fam_arr.sum()

    # Precompute attested consonants & vowels once for all candidate homeostasis checks in this step.
    pre_c_set: set[str] = set()
    pre_v_set: set[str] = set()
    for f in forms:
        for s in f.slots:
            sym = _fast_canon(s.symbol)
            if _fast_fv(sym)["syllabic"] == "+":
                pre_v_set.add(sym)
            else:
                pre_c_set.add(sym)
    pre_c_frozen = frozenset(pre_c_set)
    pre_v_frozen = frozenset(pre_v_set)

    # Try up to 5 sampled families in priority order until a homeostasis-safe, active rule is found.
    tried_families: set[RuleFamily] = set()
    rule_id_base = f"R_{branch_id}_{rule_index:04d}"

    for attempt in range(5):
        if attempt < 3:
            chosen_fam = _ORDERED_RULE_FAMILIES[int(rng.choice(len(_ORDERED_RULE_FAMILIES), p=fam_probs))]
        else:
            remaining = [f for f in _ORDERED_RULE_FAMILIES if f not in tried_families]
            chosen_fam = remaining[0] if remaining else RuleFamily.LENITION
        tried_families.add(chosen_fam)

        raw_cands = _build_candidates_for_family(
            chosen_fam,
            inventory,
            forms,
            config,
            priors,
            rng,
            f"{rule_id_base}_{attempt}",
            need_c_expansion=need_c_expansion,
            need_v_expansion=need_v_expansion,
            near_max_inv=near_max_inv,
            mean_word_len=mean_word_len,
        )
        if not raw_cands:
            continue

        # Subsample up to 6 weighted candidates for fast homeostasis + activity screening.
        if len(raw_cands) > 6:
            w_all = np.array([max(1e-6, w) for _, w in raw_cands], dtype=float)
            p_all = w_all / w_all.sum()
            pick_idx = rng.choice(len(raw_cands), size=6, replace=False, p=p_all)
            screened_pool = [raw_cands[int(i)] for i in pick_idx]
        else:
            screened_pool = raw_cands

        valid_active: list[tuple[ExecutableSoundRule, float]] = []
        valid_any: list[tuple[ExecutableSoundRule, float]] = []
        for cand_rule, cand_w in screened_pool:
            ok, affected, _, _ = _check_homeostasis_and_activity(
                cand_rule,
                inventory,
                forms,
                config,
                gram,
                pre_c=pre_c_frozen,
                pre_v=pre_v_frozen,
            )
            if not ok:
                continue
            valid_any.append((cand_rule, cand_w))
            if affected > 0:
                valid_active.append((cand_rule, cand_w))
                if len(valid_active) >= 3:
                    break

        chosen_pool = valid_active if valid_active else valid_any
        if not chosen_pool:
            continue

        w_valid = np.array([max(1e-6, w) for _, w in chosen_pool], dtype=float)
        p_valid = w_valid / w_valid.sum()
        selected_rule = chosen_pool[int(rng.choice(len(chosen_pool), p=p_valid))][0]
        # Give clean deterministic rule_id.
        selected_rule = ExecutableSoundRule(
            rule_id=rule_id_base,
            rule_family=selected_rule.rule_family,
            operation=selected_rule.operation,
            target_predicate=dict(selected_rule.target_predicate),
            feature_delta=dict(selected_rule.feature_delta),
            left_context_predicate=dict(selected_rule.left_context_predicate),
            right_context_predicate=dict(selected_rule.right_context_predicate),
            syllable_position=selected_rule.syllable_position,
            target_symbols=selected_rule.target_symbols,
            explicit_mapping=dict(selected_rule.explicit_mapping),
            second_target_predicate=dict(selected_rule.second_target_predicate),
            second_target_symbols=selected_rule.second_target_symbols,
            insert_symbol=selected_rule.insert_symbol,
            insert_side=selected_rule.insert_side,
            split_outputs=selected_rule.split_outputs,
            harmony_feature=selected_rule.harmony_feature,
            harmony_direction=selected_rule.harmony_direction,
            aspirate_devoiced=selected_rule.aspirate_devoiced,
            allow_nearest_fallback=selected_rule.allow_nearest_fallback,
            respect_compound_boundary=selected_rule.respect_compound_boundary,
            description=selected_rule.description,
        )

        # Check for Martinet push-chain (Y -> Z ordered BEFORE X -> Y).
        if float(rng.random()) < float(p_cfg.chain_shift_probability):
            escape_rule = _build_martinet_push_chain_escape(
                selected_rule,
                inventory,
                priors,
                rng,
                rule_id=f"{rule_id_base}_push",
            )
            if escape_rule is not None:
                ok_esc, esc_affected, _, _ = _check_homeostasis_and_activity(
                    escape_rule,
                    inventory,
                    forms,
                    config,
                    gram,
                    pre_c=pre_c_frozen,
                    pre_v=pre_v_frozen,
                )
                if ok_esc and esc_affected > 0:
                    # Verify sequential cascade escape_rule -> selected_rule preserves homeostasis.
                    if forms:
                        tmap_esc = inventory.copy_tone_map()
                        post_esc_forms = [
                            apply_rule_to_form(
                                f,
                                escape_rule,
                                grammar=gram,
                                prosody_cfg=config.prosody_tone,
                                tone_map=tmap_esc,
                                _skip_pre_syllabify=bool(f.syllables),
                                _skip_post_syllabify=True,
                            )[0]
                            for f in forms
                        ]
                        post_c_esc: set[str] = set()
                        post_v_esc: set[str] = set()
                        for pf in post_esc_forms:
                            for s in pf.slots:
                                sym = _fast_canon(s.symbol)
                                if _fast_fv(sym)["syllabic"] == "+":
                                    post_v_esc.add(sym)
                                else:
                                    post_c_esc.add(sym)
                        unatt_c = inventory.consonant_set - pre_c_frozen
                        unatt_v = inventory.vowel_set - pre_v_frozen
                        post_esc_inv = PhonemeInventory(
                            consonants=tuple(sorted(post_c_esc | unatt_c)),
                            vowels=tuple(sorted(post_v_esc | unatt_v)),
                            is_tonal=inventory.is_tonal,
                            tone_categories=inventory.tone_categories,
                            tone_realization_map=inventory.copy_tone_map(),
                        )
                        ok_seq, _, _, _ = _check_homeostasis_and_activity(
                            selected_rule,
                            post_esc_inv,
                            post_esc_forms,
                            config,
                            gram,
                            pre_c=frozenset(post_c_esc),
                            pre_v=frozenset(post_v_esc),
                        )
                    else:
                        ok_seq = True
                    if ok_seq:
                        return (escape_rule, selected_rule)

        return (selected_rule,)

    # Guaranteed safe fallback: conditioned non-collapsing allophonic rule (e.g. stressed vowel lengthening).
    fallback_v = inventory.vowels[0]
    return (
        ExecutableSoundRule(
            rule_id=rule_id_base,
            rule_family=RuleFamily.VOWEL_SHIFT,
            operation=RuleOperation.SUBSTITUTE,
            target_predicate=_minimal_predicate_for_symbol(fallback_v),
            feature_delta={"long": "+"},
            target_symbols=(fallback_v,),
            syllable_position="stressed",
            description=f"Homeostasis-safe stressed lengthening of {fallback_v}",
        ),
    )


# ---------------------------------------------------------------------------
# `$CLASS_ID` / `{a, b}` DSL Projection & `PhonemeClassFile` Compiler (`B8`)
# ---------------------------------------------------------------------------


def _sanitize_class_id(raw: str) -> str:
    """Sanitize a string into a strict `_CLASS_ID_RE`-compliant identifier (zero ``__``)."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.upper())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        return "CLS_SEG"
    if not cleaned[0].isalpha():
        cleaned = f"CLS_{cleaned}"
    return cleaned


def _synthetic_class_id_for_predicate(predicate: Mapping[str, FeatureValue]) -> str:
    """Return the deterministic sanitized synthetic ``CLS_*`` ID for a custom feature bundle."""
    key = tuple(sorted(predicate.items()))
    parts = [f"{'POS' if v == '+' else ('NEG' if v == '-' else 'ZERO')}_{k}" for k, v in key]
    return _sanitize_class_id("CLS_" + "_".join(parts[:3]))


def _predicate_to_dsl_atom(
    predicate: Mapping[str, FeatureValue],
    explicit_symbols: tuple[str, ...] = (),
    inventory_segments: Iterable[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Compile a target/context predicate into a valid DSL atom (single symbol, `{a, b}`, or `$CLASS_ID`).

    Guarantees strictly zero ``!`` negation and zero ``__`` in class IDs.
    """
    if explicit_symbols:
        unique = tuple(sorted(dict.fromkeys(canonicalize_bipa_token(s) for s in explicit_symbols)))
        if len(unique) == 1:
            return unique[0], ()
        return "{" + ", ".join(unique) + "}", ()

    if not predicate:
        return "", ()

    key = tuple(sorted(predicate.items()))
    std_cls = _BUNDLE_TO_CLASS_ID.get(key)
    if std_cls is not None:
        return f"${std_cls}", (std_cls,)

    # Check common semantic aliases (e.g., {"syllabic": "+", "long": "-"} -> $VOWEL or inline braces).
    matched = members_of_feature_bundle(predicate, inventory=inventory_segments)
    if 1 <= len(matched) <= 6:
        if len(matched) == 1:
            return matched[0], ()
        return "{" + ", ".join(matched) + "}", ()

    # Match against closest super-class name if exact match fails, or build clean deterministic class ID.
    if predicate.get("syllabic") == "+":
        if predicate.get("back") == "-":
            return "$FRONT_VOWEL", ("FRONT_VOWEL",)
        if predicate.get("back") == "+":
            return "$BACK_VOWEL", ("BACK_VOWEL",)
        if predicate.get("high") == "+":
            return "$HIGH_VOWEL", ("HIGH_VOWEL",)
        if predicate.get("low") == "+":
            return "$LOW_VOWEL", ("LOW_VOWEL",)
        if predicate.get("round") == "+":
            return "$ROUND_VOWEL", ("ROUND_VOWEL",)
        if predicate.get("long") == "+":
            return "$LONG_VOWEL", ("LONG_VOWEL",)
        if predicate.get("nasal") == "+":
            return "$NASAL_VOWEL", ("NASAL_VOWEL",)
        return "$VOWEL", ("VOWEL",)

    if predicate.get("syllabic") == "-":
        if predicate.get("nasal") == "+":
            return "$NASAL", ("NASAL",)
        if predicate.get("sonorant") == "-" and predicate.get("continuant") == "-":
            if predicate.get("voice") == "+":
                return "$VOICED_STOP", ("VOICED_STOP",)
            if predicate.get("voice") == "-":
                return "$VOICELESS_STOP", ("VOICELESS_STOP",)
            return "$STOP", ("STOP",)
        if predicate.get("sonorant") == "-" and predicate.get("continuant") == "+":
            return "$FRICATIVE", ("FRICATIVE",)
        if predicate.get("sonorant") == "-":
            if predicate.get("voice") == "+":
                return "$VOICED_OBSTRUENT", ("VOICED_OBSTRUENT",)
            if predicate.get("voice") == "-":
                return "$VOICELESS_OBSTRUENT", ("VOICELESS_OBSTRUENT",)
            return "$OBSTRUENT", ("OBSTRUENT",)
        if predicate.get("consonantal") == "-" and predicate.get("sonorant") == "+":
            return "$GLIDE", ("GLIDE",)
        if predicate.get("sonorant") == "+":
            return "$SONORANT", ("SONORANT",)
        return "$CONSONANT", ("CONSONANT",)

    # Fallback: clean synthetic class ID with single underscores only.
    cid = _synthetic_class_id_for_predicate(predicate)
    return f"${cid}", (cid,)


def _dsl_environment_parts(
    rule: ExecutableSoundRule,
    inventory_segments: Iterable[str] | None = None,
) -> tuple[str, str, list[str]]:
    """Build ``(left_str, right_str, referenced_class_ids)`` for rule environments."""
    refs: list[str] = []
    left_str, left_refs = _predicate_to_dsl_atom(rule.left_context_predicate, inventory_segments=inventory_segments)
    right_str, right_refs = _predicate_to_dsl_atom(rule.right_context_predicate, inventory_segments=inventory_segments)
    refs.extend(left_refs)
    refs.extend(right_refs)

    pos = rule.syllable_position
    if pos == "word_initial" and not left_str:
        left_str = "#"
    elif pos == "word_final" and not right_str:
        right_str = "#"
    elif pos == "intervocalic":
        if not left_str:
            left_str = "$VOWEL"
            refs.append("VOWEL")
        if not right_str:
            right_str = "$VOWEL"
            refs.append("VOWEL")
    elif pos == "coda" and not right_str:
        right_str = "#"

    return left_str, right_str, refs


def _format_dsl_environment(
    rule: ExecutableSoundRule,
    inventory_segments: Iterable[str] | None = None,
) -> tuple[str, list[str]]:
    """Build optional `` / LEFT _ RIGHT`` suffix and collect any referenced class IDs."""
    left_str, right_str, refs = _dsl_environment_parts(rule, inventory_segments=inventory_segments)
    if not left_str and not right_str:
        return "", refs
    left_part = f"{left_str} " if left_str else ""
    right_part = f" {right_str}" if right_str else ""
    return f" / {left_part}_{right_part}", refs


def compile_rule_dsl_projection(
    rule: ExecutableSoundRule,
    inventory_segments: Iterable[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Compile an ``ExecutableSoundRule`` into ``(dsl_projection, referenced_class_ids)``."""
    refs: list[str] = []
    env_str, env_refs = _format_dsl_environment(rule, inventory_segments=inventory_segments)

    if rule.operation is RuleOperation.TONOGENESIS_CODA:
        return "{ʔ, h} > Ø / _ #", ()

    if rule.operation is RuleOperation.REGISTROGENESIS_ONSET:
        return "$VOICED_OBSTRUENT > $VOICELESS_OBSTRUENT / # _", ("VOICED_OBSTRUENT", "VOICELESS_OBSTRUENT")

    if rule.operation is RuleOperation.DELETE:
        lhs, lhs_refs = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        if not lhs:
            lhs = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(lhs_refs)
        refs.extend(env_refs)
        return f"{lhs} > Ø{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.EPENTHESIS:
        ins = rule.insert_symbol or "ə"
        anchor, anchor_refs = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        left_str, right_str, ep_env_refs = _dsl_environment_parts(
            rule, inventory_segments=inventory_segments
        )
        if anchor:
            refs.extend(anchor_refs)
            if rule.insert_side == "before":
                right_str = f"{anchor} {right_str}" if right_str else anchor
            else:
                left_str = f"{left_str} {anchor}" if left_str else anchor
        refs.extend(ep_env_refs)
        if not left_str and not right_str:
            ep_env_str = ""
        else:
            left_part = f"{left_str} " if left_str else ""
            right_part = f" {right_str}" if right_str else ""
            ep_env_str = f" / {left_part}_{right_part}"
        return f"Ø > {ins}{ep_env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.COALESCE:
        lhs1, r1 = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        lhs2, r2 = _predicate_to_dsl_atom(
            rule.second_target_predicate, rule.second_target_symbols, inventory_segments=inventory_segments
        )
        if not lhs1:
            lhs1 = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(r1)
        if not lhs2:
            lhs2 = "$GLIDE"
            refs.append("GLIDE")
        else:
            refs.extend(r2)
        if rule.explicit_mapping:
            outs = tuple(sorted(dict.fromkeys(rule.explicit_mapping.values())))
            rhs = outs[0] if len(outs) == 1 else "{" + ", ".join(outs) + "}"
        elif rule.insert_symbol is not None:
            rhs = rule.insert_symbol
        else:
            rhs_pred = dict(rule.target_predicate)
            rhs_pred.update(rule.feature_delta)
            rhs, rr = _predicate_to_dsl_atom(rhs_pred, inventory_segments=inventory_segments)
            if not rhs:
                rhs = "$CONSONANT"
                refs.append("CONSONANT")
            else:
                refs.extend(rr)
        refs.extend(env_refs)
        return f"{lhs1} {lhs2} > {rhs}{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.SPLIT:
        lhs, r1 = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        if not lhs:
            lhs = "$VOWEL"
            refs.append("VOWEL")
        else:
            refs.extend(r1)
        refs.extend(env_refs)
        if rule.split_outputs is not None:
            rhs = f"{rule.split_outputs[0]} {rule.split_outputs[1]}"
        else:
            rhs = "$VOWEL $VOWEL"
            refs.append("VOWEL")
        return f"{lhs} > {rhs}{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.METATHESIS:
        lhs1, r1 = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        lhs2, r2 = _predicate_to_dsl_atom(
            rule.second_target_predicate, rule.second_target_symbols, inventory_segments=inventory_segments
        )
        refs.extend(r1)
        refs.extend(r2)
        refs.extend(env_refs)
        a1 = lhs1 or "$STOP"
        a2 = lhs2 or "$LIQUID"
        if a1 == "$STOP":
            refs.append("STOP")
        if a2 == "$LIQUID":
            refs.append("LIQUID")
        return f"{a1} {a2} > {a2} {a1}{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.COMPENSATORY_LENGTHENING:
        lhs_v, rv = _predicate_to_dsl_atom(
            rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
        )
        lhs_c, rc = _predicate_to_dsl_atom(
            rule.second_target_predicate, rule.second_target_symbols, inventory_segments=inventory_segments
        )
        if not lhs_v:
            lhs_v = "$VOWEL"
            refs.append("VOWEL")
        else:
            refs.extend(rv)
        if not lhs_c:
            lhs_c = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(rc)
        refs.append("LONG_VOWEL")
        refs.extend(env_refs)
        return f"{lhs_v} {lhs_c} > $LONG_VOWEL{env_str}", tuple(dict.fromkeys(refs))

    if rule.operation is RuleOperation.VOWEL_HARMONY:
        refs.append("VOWEL")
        if rule.harmony_direction == "progressive":
            return "$VOWEL > $VOWEL / $VOWEL _", ("VOWEL",)
        return "$VOWEL > $VOWEL / _ $VOWEL", ("VOWEL",)

    # Default: SUBSTITUTE
    lhs, lhs_refs = _predicate_to_dsl_atom(
        rule.target_predicate, rule.target_symbols, inventory_segments=inventory_segments
    )
    if not lhs:
        lhs = "$CONSONANT"
        refs.append("CONSONANT")
    else:
        refs.extend(lhs_refs)
    if rule.explicit_mapping:
        outs = tuple(sorted(dict.fromkeys(rule.explicit_mapping.values())))
        rhs = outs[0] if len(outs) == 1 else "{" + ", ".join(outs) + "}"
    else:
        rhs_pred = dict(rule.target_predicate)
        rhs_pred.update(rule.feature_delta)
        rhs, rhs_refs = _predicate_to_dsl_atom(rhs_pred, inventory_segments=inventory_segments)
        if not rhs:
            rhs = "$CONSONANT"
            refs.append("CONSONANT")
        else:
            refs.extend(rhs_refs)
    refs.extend(env_refs)
    dsl = f"{lhs} > {rhs}{env_str}"
    assert "!" not in dsl
    return dsl, tuple(dict.fromkeys(refs))


def to_chronological_rule_truth(
    rule: ExecutableSoundRule,
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    affected_form_count: int = 0,
    caused_merger: bool = False,
    caused_split: bool = False,
    caused_tonogenesis: bool | None = None,
    inventory_segments: Iterable[str] | None = None,
) -> ChronologicalRuleTruth:
    """Convert an ``ExecutableSoundRule`` into a validated ``ChronologicalRuleTruth`` sidecar record."""
    dsl, ref_classes = compile_rule_dsl_projection(rule, inventory_segments=inventory_segments)
    is_tono = (
        caused_tonogenesis
        if caused_tonogenesis is not None
        else rule.operation in (RuleOperation.TONOGENESIS_CODA, RuleOperation.REGISTROGENESIS_ONSET)
    )
    return ChronologicalRuleTruth(
        rule_id=rule.rule_id,
        branch_id=branch_id,
        step_order=step_order,
        time_from_root_ky=time_from_root_ky,
        rule_family=rule.rule_family,
        target_predicate=dict(rule.target_predicate),
        feature_delta=dict(rule.feature_delta),
        left_context_predicate=dict(rule.left_context_predicate),
        right_context_predicate=dict(rule.right_context_predicate),
        syllable_position=rule.syllable_position,
        dsl_projection=dsl,
        referenced_class_ids=ref_classes,
        affected_form_count=affected_form_count,
        caused_merger=caused_merger,
        caused_split=caused_split,
        caused_tonogenesis=is_tono,
    )


def compile_phoneme_classes_file(
    family_id: str,
    rules: Sequence[ExecutableSoundRule | ChronologicalRuleTruth],
    inventories: Sequence[PhonemeInventory | Iterable[str]],
) -> PhonemeClassFile:
    """Compile one unscoped family-wide ``PhonemeClassFile`` (``phoneme-classes-v1``) solving ``B8``.

    - Takes the family-wide union of all canonical BIPA segments across ``inventories``.
    - Emits **exactly one unscoped (``scope_node_ids=()``) ``PhonemeClassDefinition``
      per ``class_id``** with strictly valid class IDs (zero ``__``, zero leading ``$``)
      and non-empty canonical BIPA ``members``.
    """
    family_segments: set[str] = set()
    for inv in inventories:
        segs: Iterable[str] = inv.all_segments if isinstance(inv, PhonemeInventory) else inv
        for raw in segs:
            if is_boundary_token(raw) or is_chao_tone_token(raw):
                continue
            canon = canonicalize_bipa_token(raw)
            if is_known_bipa_segment(canon):
                family_segments.add(canon)

    referenced_ids: set[str] = set()
    custom_bundles: dict[str, dict[str, FeatureValue]] = {}

    def _register_custom_predicate(pred: Mapping[str, FeatureValue]) -> None:
        if not pred:
            return
        synth_cid = _synthetic_class_id_for_predicate(pred)
        if synth_cid not in STANDARD_NATURAL_CLASSES and synth_cid not in custom_bundles:
            custom_bundles[synth_cid] = dict(pred)
        for seg_scope in (family_segments, None):
            _, atom_refs = _predicate_to_dsl_atom(pred, inventory_segments=seg_scope)
            for raw_cid in atom_refs:
                san_cid = _sanitize_class_id(raw_cid)
                if san_cid not in STANDARD_NATURAL_CLASSES and san_cid not in custom_bundles:
                    custom_bundles[san_cid] = dict(pred)

    for item in rules:
        if isinstance(item, ChronologicalRuleTruth):
            referenced_ids.update(item.referenced_class_ids)
            for match in _CLASS_ID_REF_RE.finditer(item.dsl_projection):
                referenced_ids.add(match.group(1))
            rhs_pred: dict[str, FeatureValue] = dict(item.target_predicate)
            rhs_pred.update(item.feature_delta)
            for pred in (
                item.target_predicate,
                item.left_context_predicate,
                item.right_context_predicate,
                rhs_pred,
            ):
                _register_custom_predicate(pred)
        else:
            dsl, refs = compile_rule_dsl_projection(item, inventory_segments=family_segments)
            referenced_ids.update(refs)
            for match in _CLASS_ID_REF_RE.finditer(dsl):
                referenced_ids.add(match.group(1))
            for sym in item.target_symbols + item.second_target_symbols:
                if is_known_bipa_segment(sym):
                    family_segments.add(sym)
            for k, v in item.explicit_mapping.items():
                if is_known_bipa_segment(k):
                    family_segments.add(k)
                if is_known_bipa_segment(v):
                    family_segments.add(v)
            if item.insert_symbol and is_known_bipa_segment(item.insert_symbol):
                family_segments.add(item.insert_symbol)
            if item.split_outputs:
                for sp in item.split_outputs:
                    if is_known_bipa_segment(sp):
                        family_segments.add(sp)
            # Capture predicate bundles for every custom/synthetic class ID (including second target & derived RHS).
            rhs_pred_exec: dict[str, FeatureValue] = dict(item.target_predicate)
            rhs_pred_exec.update(item.feature_delta)
            for pred in (
                item.target_predicate,
                item.second_target_predicate,
                item.left_context_predicate,
                item.right_context_predicate,
                rhs_pred_exec,
            ):
                _register_custom_predicate(pred)

    # Always include core baseline natural classes that have members in the family union.
    core_classes = ("VOWEL", "CONSONANT", "STOP", "FRICATIVE", "NASAL", "SONORANT", "OBSTRUENT")
    for core_cid in core_classes:
        if members_of_feature_bundle(STANDARD_NATURAL_CLASSES[core_cid], inventory=family_segments):
            referenced_ids.add(core_cid)

    definitions: list[PhonemeClassDefinition] = []
    # Deduplicate AFTER _sanitize_class_id so colliding raw IDs never produce duplicate class_id entries.
    sanitized_ids = sorted({_sanitize_class_id(raw_cid) for raw_cid in referenced_ids})
    for cid in sanitized_ids:
        bundle = STANDARD_NATURAL_CLASSES.get(cid) or custom_bundles.get(cid)
        if bundle is not None:
            members = members_of_feature_bundle(bundle, inventory=family_segments)
            if not members:
                # Fallback to global BIPA closure so every referenced $CLASS_ID is guaranteed non-empty.
                members = members_of_feature_bundle(bundle, inventory=None)
            feat_labels = tuple(f"{val}{feat}" for feat, val in sorted(bundle.items()))
        else:
            members = tuple(sorted(family_segments)) or ("a",)
            feat_labels = ()

        definitions.append(
            PhonemeClassDefinition(
                class_id=cid,
                features=feat_labels,
                members=members,
                scope_node_ids=(),
                description=f"Family-wide union natural class ${cid}",
            )
        )

    return PhonemeClassFile(
        family_id=family_id,
        classes=tuple(definitions),
        phonemes=(),
    )


__all__ = [
    "ExecutableSoundRule",
    "RuleOperation",
    "SyllablePosition",
    "apply_rule_to_form",
    "compile_phoneme_classes_file",
    "compile_rule_dsl_projection",
    "sample_family_rule_propensities",
    "sample_next_sound_rule",
    "to_chronological_rule_truth",
]
