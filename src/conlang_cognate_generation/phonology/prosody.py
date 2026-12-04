"""3-stage Haudricourt–Thurgood–Gedney tonogenesis, registrogenesis, contour drift, and Goldsmith REDOCK.

Implements:
- **System-wide tone initialization (Patch P3.4):** When an atonal lineage undergoes
  tonogenesis or registrogenesis, every syllable of every word receives an explicit
  ``ToneAuto`` (with unmarked modal smooth syllables receiving default ``"A"`` /
  ``("M",)`` -> ``"³³"``).
- **Stage 1 (Coda-driven tonogenesis):** Laryngeal coda loss (``*-ʔ`` -> ``B``,
  ``*-h`` -> ``C``, checked oral stops -> ``D``, unmarked smooth -> ``A``), emitting
  ``EdgeTag.TRANSPHON`` from deleted coda to nucleus/tone plus ``EdgeTag.DEL``.
- **Stage 2 (Onset-driven register split / registrogenesis):** Onset voicing
  neutralization (``*b/*d/*g > p/t/k`` or ``pʰ/tʰ/kʰ``) splitting existing tones into
  Upper/High (``1``) vs Lower/Low (``2``) registers (``A->A1/A2``, ``B->B1/B2``,
  ``C->C1/C2``, ``D->D1/D2``) or initiating a 2-way register system on an atonal
  lineage, emitting ``EdgeTag.TRANSPHON`` plus ``EdgeTag.SUB``.
- **Stage 3 (Contour drift & tone-box mergers):** Mutates per-lineage
  ``tone_realization_map`` (contour flip-flops preserving category identity) or merges
  two tone categories.
- **Inter-syllabic Goldsmith Tonal Stability (``EdgeTag.REDOCK``):** Floating tone
  redocking onto the adjacent surviving vowel nucleus on vowel deletion, capped at
  ``ProsodyToneConfig.max_targets_per_tbu``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np

from conlang_cognate_generation.phonology.features import (
    ToneLevel,
    apply_feature_delta,
    canonicalize_bipa_token,
    get_feature_vector,
    is_chao_tone_token,
    normalize_tone_targets,
    parse_chao_tone,
    realize_tone_autosegment,
)
from conlang_cognate_generation.phonology.inventory import PhonemeInventory
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.schemas.config import ProsodyToneConfig
from conlang_cognate_generation.schemas.word_state import (
    BoundarySlot,
    DerivationEdge,
    EdgeTag,
    SegSlot,
    ToneAuto,
    WordForm,
)

# Canonical default H/M/L targets and Chao contours for 3-stage Haudricourt-Gedney categories.
DEFAULT_STAGE1_TARGETS: Final[dict[str, tuple[ToneLevel, ...]]] = {
    "A": ("M",),
    "B": ("M", "H"),
    "C": ("M", "L"),
    "D": ("H",),
}

DEFAULT_STAGE1_CHAO: Final[dict[str, str]] = {
    "A": "³³",
    "B": "³⁵",
    "C": "³¹",
    "D": "⁴⁴",
}

DEFAULT_STAGE2_TARGETS: Final[dict[str, tuple[ToneLevel, ...]]] = {
    "A1": ("H",),
    "A2": ("L", "M"),
    "B1": ("M", "H"),
    "B2": ("L", "H"),
    "C1": ("H", "L"),
    "C2": ("M", "L"),
    "D1": ("H",),
    "D2": ("L",),
    "R1": ("H",),
    "R2": ("L",),
}

DEFAULT_STAGE2_CHAO: Final[dict[str, str]] = {
    "A1": "⁵⁵",
    "A2": "²¹",
    "B1": "³⁵",
    "B2": "¹³",
    "C1": "⁵¹",
    "C2": "³¹",
    "D1": "⁴⁴",
    "D2": "²²",
    "R1": "⁵⁵",
    "R2": "²¹",
}


@dataclass(frozen=True, slots=True)
class TonogenesisResult:
    """Outcome of a lexicon-wide tonogenesis, registrogenesis, or tone-drift step."""

    stage: Literal["coda_tonogenesis", "onset_registrogenesis", "contour_drift", "tone_merger"]
    forms: tuple[WordForm, ...]
    inventory: PhonemeInventory
    edges: tuple[DerivationEdge, ...]
    affected_form_count: int
    details: dict[str, str | int | float | bool | None] = field(default_factory=dict)


def chao_to_targets(chao: str, *, max_targets: int = 3) -> tuple[ToneLevel, ...]:
    """Convert a superscript Chao pitch string (e.g. ``'³⁵'``, ``'²¹⁴'``) to H/M/L targets."""
    levels = parse_chao_tone(chao)
    raw: list[ToneLevel] = []
    for lvl in levels:
        if lvl >= 4:
            raw.append("H")
        elif lvl <= 2:
            raw.append("L")
        else:
            raw.append("M")
    return normalize_tone_targets(tuple(raw), max_targets=max_targets)


def _targets_for_category(
    category: str,
    tone_map: Mapping[str, str],
    *,
    max_targets: int,
) -> tuple[ToneLevel, ...]:
    """Derive normalized H/M/L targets for ``category`` consistent with ``tone_map``."""
    if category in DEFAULT_STAGE1_TARGETS and category not in tone_map:
        return normalize_tone_targets(DEFAULT_STAGE1_TARGETS[category], max_targets=max_targets)
    if category in DEFAULT_STAGE2_TARGETS and category not in tone_map:
        return normalize_tone_targets(DEFAULT_STAGE2_TARGETS[category], max_targets=max_targets)
    chao = tone_map.get(category)
    if chao is not None and is_chao_tone_token(chao):
        return chao_to_targets(chao, max_targets=max_targets)
    if category in DEFAULT_STAGE1_TARGETS:
        return normalize_tone_targets(DEFAULT_STAGE1_TARGETS[category], max_targets=max_targets)
    if category in DEFAULT_STAGE2_TARGETS:
        return normalize_tone_targets(DEFAULT_STAGE2_TARGETS[category], max_targets=max_targets)
    return ("M",)


_SINGLE_DIGIT_CHAO_TONES: Final[tuple[str, ...]] = ("⁵", "⁴", "³", "²", "¹")


def adjust_boundaries_for_kept_indices(
    boundaries: Sequence[BoundarySlot],
    kept_old_indices: Sequence[int],
    *,
    kept_slots: Sequence[SegSlot] | None = None,
) -> tuple[BoundarySlot, ...]:
    """Re-index ``BoundarySlot``s after removing slots, prioritizing opaque ``+`` on collision."""
    if not boundaries or len(kept_old_indices) <= 1:
        return ()

    n_new = len(kept_old_indices)
    grouped: dict[int, list[BoundarySlot]] = {}

    for b in sorted(boundaries, key=lambda item: item.after_slot_index):
        # Count how many kept slots lie at or to the left of b.after_slot_index.
        left_count = sum(1 for old_i in kept_old_indices if old_i <= b.after_slot_index)
        right_count = n_new - left_count
        if left_count == 0 or right_count == 0:
            continue
        new_after = left_count - 1
        if new_after >= n_new - 1:
            continue
        grouped.setdefault(new_after, []).append(b)

    new_boundaries: list[BoundarySlot] = []
    for new_after in sorted(grouped):
        colliding = grouped[new_after]
        # Prioritize opaque '+' compound boundaries over transparent '-' affix boundaries.
        chosen = next((b for b in colliding if b.symbol == "+"), colliding[0])
        if kept_slots is not None:
            left_mid = kept_slots[new_after].morph_id
            right_mid = kept_slots[new_after + 1].morph_id
        else:
            left_mid = colliding[0].left_morph_id
            right_mid = colliding[-1].right_morph_id
        if left_mid == right_mid:
            continue
        new_boundaries.append(
            chosen.model_copy(
                update={
                    "after_slot_index": new_after,
                    "left_morph_id": left_mid,
                    "right_morph_id": right_mid,
                }
            )
        )

    return tuple(new_boundaries)


def _sample_chao_for_role(
    role: Literal["level_mid", "rising", "falling", "high", "low"],
    priors: BundledPriors | None,
    rng: np.random.Generator | None,
    *,
    max_targets: int,
    exclude: set[str],
) -> str:
    """Pick a Chao contour calibrated to ``priors.tonogenesis.chao_tone_probs``."""
    if max_targets == 1:
        preferred_single: dict[str, tuple[str, ...]] = {
            "level_mid": ("³", "⁴", "²"),
            "rising": ("⁵", "⁴", "³"),
            "falling": ("¹", "²", "³"),
            "high": ("⁵", "⁴", "³"),
            "low": ("¹", "²", "³"),
        }
        pool_order = [c for c in preferred_single[role] if c not in exclude]
        if not pool_order:
            pool_order = [c for c in _SINGLE_DIGIT_CHAO_TONES if c not in exclude]
        if not pool_order:
            pool_order = list(preferred_single[role])
        if priors is not None and rng is not None:
            weights = np.array(
                [
                    max(
                        0.01,
                        float(
                            priors.tonogenesis.chao_tone_probs.get(
                                c,
                                priors.tonogenesis.chao_tone_probs.get(c + c, 0.02),
                            )
                        ),
                    )
                    for c in pool_order
                ],
                dtype=float,
            )
            probs = weights / weights.sum()
            return pool_order[int(rng.choice(len(pool_order), p=probs))]
        if rng is not None:
            return pool_order[int(rng.integers(0, len(pool_order)))]
        return pool_order[0]

    preferred: dict[str, tuple[str, ...]] = {
        "level_mid": ("³³", "²²", "⁴⁴"),
        "rising": ("³⁵", "²⁴", "¹³", "³⁴"),
        "falling": ("³¹", "⁵³", "²¹", "⁴²", "⁵¹"),
        "high": ("⁵⁵", "⁴⁴", "⁵³", "³⁵"),
        "low": ("²¹", "¹¹", "²²", "¹³", "³¹"),
    }
    pool_order = [c for c in preferred[role] if len(c) <= max_targets and c not in exclude]
    if priors is not None and rng is not None and pool_order:
        weights = np.array(
            [max(0.01, float(priors.tonogenesis.chao_tone_probs.get(c, 0.02))) for c in pool_order],
            dtype=float,
        )
        probs = weights / weights.sum()
        return pool_order[int(rng.choice(len(pool_order), p=probs))]
    if pool_order:
        return pool_order[0]
    for fallback in ("³³", "⁵⁵", "³¹", "³⁵", "²¹", "¹¹", "⁴⁴", "¹³", "⁵³", *_SINGLE_DIGIT_CHAO_TONES):
        if len(fallback) <= max_targets and fallback not in exclude:
            return fallback
    return "³³"


def build_stage1_tone_map(
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, str]:
    """Construct a Stage-1 Haudricourt tone realization map (A, B, C, D -> Chao)."""
    max_t = prosody_cfg.max_targets_per_tbu
    if priors is None or rng is None:
        if max_t == 1:
            return {"A": "³", "B": "⁵", "C": "¹", "D": "⁴"}
        return dict(DEFAULT_STAGE1_CHAO)

    used: set[str] = set()
    # Unmarked smooth default "A" stays canonical "³³" (or "³" if max_targets == 1) per Patch P3.4.
    chao_a = "³" if max_t == 1 else "³³"
    used.add(chao_a)
    chao_b = _sample_chao_for_role("rising", priors, rng, max_targets=max_t, exclude=used)
    used.add(chao_b)
    chao_c = _sample_chao_for_role("falling", priors, rng, max_targets=max_t, exclude=used)
    used.add(chao_c)
    chao_d = _sample_chao_for_role("high", priors, rng, max_targets=max_t, exclude=used)
    return {"A": chao_a, "B": chao_b, "C": chao_c, "D": chao_d}


def build_stage2_tone_map(
    existing_categories: Sequence[str],
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, str]:
    """Construct a Stage-2 Gedney register-split tone realization map (X1 high / X2 low)."""
    max_t = prosody_cfg.max_targets_per_tbu
    base_cats = list(existing_categories) if existing_categories else ["A"]
    tone_map: dict[str, str] = {}
    used: set[str] = set()

    for cat in base_cats:
        c1 = f"{cat}1"
        c2 = f"{cat}2"
        if priors is None or rng is None:
            v1 = DEFAULT_STAGE2_CHAO.get(c1, "⁵⁵" if max_t >= 2 else "⁵")
            v2 = DEFAULT_STAGE2_CHAO.get(c2, "²¹" if max_t >= 2 else "¹")
            if max_t == 1:
                v1 = v1[0]
                v2 = v2[0]
            tone_map[c1] = v1
            tone_map[c2] = v2
            used.update((v1, v2))
        else:
            default_v1 = DEFAULT_STAGE2_CHAO.get(c1)
            default_v2 = DEFAULT_STAGE2_CHAO.get(c2)
            if default_v1 is not None and max_t == 1:
                default_v1 = default_v1[0]
            if default_v2 is not None and max_t == 1:
                default_v2 = default_v2[0]
            if default_v1 is not None and len(default_v1) <= max_t and default_v1 not in used and rng.random() < 0.6:
                v1 = default_v1
            else:
                v1 = _sample_chao_for_role("high", priors, rng, max_targets=max_t, exclude=used)
            used.add(v1)
            if default_v2 is not None and len(default_v2) <= max_t and default_v2 not in used and rng.random() < 0.6:
                v2 = default_v2
            else:
                v2 = _sample_chao_for_role("low", priors, rng, max_targets=max_t, exclude=used)
            used.add(v2)
            tone_map[c1] = v1
            tone_map[c2] = v2

    return tone_map


def initialize_system_wide_tones(
    form: WordForm,
    *,
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar | None = None,
    default_category: str = "A",
) -> WordForm:
    """Ensure EVERY syllable in ``form`` carries an explicit docked ``ToneAuto`` (Patch P3.4)."""
    syllabified = syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    existing_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in syllabified.tones}

    active_default_cat = default_category
    if tone_map and active_default_cat not in tone_map:
        for cand in ("A", "A1", "A2", "R1"):
            if cand in tone_map:
                active_default_cat = cand
                break
        else:
            active_default_cat = next(iter(tone_map))

    default_chao = tone_map.get(active_default_cat)
    if default_chao is None:
        default_chao = "³" if prosody_cfg.max_targets_per_tbu == 1 else "³³"
    default_targets = _targets_for_category(
        active_default_cat,
        tone_map,
        max_targets=prosody_cfg.max_targets_per_tbu,
    )

    new_tones: list[ToneAuto] = []
    for syl in syllabified.syllables:
        nuc_id = syl.nucleus_slot_ids[0]
        existing = existing_by_nuc.get(nuc_id)
        if existing is not None:
            cat = existing.tone_category or active_default_cat
            # Preserve custom / redocked surface_chao instead of clobbering it with tone_map[cat].
            if existing.surface_chao is not None:
                chao = existing.surface_chao
            else:
                chao = tone_map.get(cat, default_chao)
            targets = normalize_tone_targets(
                existing.targets,
                max_targets=prosody_cfg.max_targets_per_tbu,
            )
            new_tones.append(
                existing.model_copy(
                    update={
                        "tone_category": cat,
                        "targets": targets,
                        "surface_chao": chao,
                        "docked_nucleus_slot_id": nuc_id,
                    }
                )
            )
        else:
            tid = f"t_{nuc_id}"
            suffix = 1
            while tid in used_tone_ids:
                tid = f"t_{nuc_id}_{suffix}"
                suffix += 1
            used_tone_ids.add(tid)
            new_tones.append(
                ToneAuto(
                    tone_id=tid,
                    targets=default_targets,
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=default_chao,
                    tone_category=active_default_cat,
                )
            )

    updated = syllabified.model_copy(update={"tones": tuple(new_tones)})
    return syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)


def apply_coda_tonogenesis_to_form(
    form: WordForm,
    *,
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_tono_coda",
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
) -> tuple[WordForm, tuple[DerivationEdge, ...], bool]:
    """Apply Stage-1 Haudricourt coda-driven tonogenesis to a single ``WordForm``.

    - Deletes coda ``ʔ`` (assigning category ``"B"``) and coda ``h`` (assigning ``"C"``),
      emitting both ``EdgeTag.TRANSPHON`` (coda -> nucleus & tone) and ``EdgeTag.DEL``.
    - Assigns category ``"D"`` to checked oral-stop coda syllables and ``"A"`` to unmarked
      smooth syllables so **every** syllable receives an explicit ``ToneAuto`` (Patch P3.4).
    """
    syllabified = syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    slot_by_id: dict[str, SegSlot] = {s.slot_id: s for s in syllabified.slots}
    old_index_by_id: dict[str, int] = {s.slot_id: idx for idx, s in enumerate(syllabified.slots)}
    tgt_form_id = target_form_id or form.form_id

    existing_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in syllabified.tones}

    deleted_slot_ids: set[str] = set()
    new_tones: list[ToneAuto] = []
    edges: list[DerivationEdge] = []
    edge_idx = edge_counter_start
    changed = False

    def next_edge_id() -> str:
        nonlocal edge_idx
        eid = f"{event_id}_e{edge_idx:04d}"
        edge_idx += 1
        return eid

    for syl in syllabified.syllables:
        nuc_id = syl.nucleus_slot_ids[0]
        coda_slots = [slot_by_id[cid] for cid in syl.coda_slot_ids]

        # Inspect coda for laryngeal triggers ʔ or h, or checked oral obstruent stop.
        trigger_slot: SegSlot | None = None
        category = "A"
        for c_slot in reversed(coda_slots):
            sym = canonicalize_bipa_token(c_slot.symbol)
            if sym == "ʔ":
                trigger_slot = c_slot
                category = "B"
                break
            if sym == "h":
                trigger_slot = c_slot
                category = "C"
                break

        if trigger_slot is None and coda_slots:
            last_fv = get_feature_vector(coda_slots[-1].symbol)
            if last_fv["sonorant"] == "-" and last_fv["continuant"] == "-":
                category = "D"

        chao = tone_map.get(category)
        if chao is None:
            chao = DEFAULT_STAGE1_CHAO.get(category, "³³")
            if prosody_cfg.max_targets_per_tbu == 1:
                chao = chao[0]
        targets = _targets_for_category(category, tone_map, max_targets=prosody_cfg.max_targets_per_tbu)

        existing = existing_by_nuc.get(nuc_id)
        if existing is not None:
            tone_id = existing.tone_id
        else:
            tone_id = f"t_{nuc_id}"
            suffix = 1
            while tone_id in used_tone_ids:
                tone_id = f"t_{nuc_id}_{suffix}"
                suffix += 1
            used_tone_ids.add(tone_id)
            changed = True

        tone_auto = ToneAuto(
            tone_id=tone_id,
            targets=targets,
            docked_nucleus_slot_id=nuc_id,
            surface_chao=chao,
            tone_category=category,
        )
        new_tones.append(tone_auto)

        if existing is not None and (
            existing.tone_category != category or existing.surface_chao != chao
        ):
            changed = True

        # Delete laryngeal coda if word retains >= 1 slot and emit TRANSPHON + DEL.
        if trigger_slot is not None and (len(syllabified.slots) - len(deleted_slot_ids) > 1):
            deleted_slot_ids.add(trigger_slot.slot_id)
            changed = True
            edges.append(
                DerivationEdge(
                    edge_id=next_edge_id(),
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.TRANSPHON,
                    source_form_id=form.form_id,
                    target_form_id=tgt_form_id,
                    source_slot_ids=(trigger_slot.slot_id,),
                    target_slot_ids=(nuc_id,),
                    target_tone_ids=(tone_id,),
                    note=f"coda {trigger_slot.symbol} -> tone {category} ({chao})",
                )
            )
            edges.append(
                DerivationEdge(
                    edge_id=next_edge_id(),
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.DEL,
                    source_form_id=form.form_id,
                    target_form_id=tgt_form_id,
                    source_slot_ids=(trigger_slot.slot_id,),
                    target_slot_ids=(),
                    note=f"laryngeal coda {trigger_slot.symbol} lost in tonogenesis",
                )
            )

    kept_slots = tuple(s for s in syllabified.slots if s.slot_id not in deleted_slot_ids)
    kept_old_indices = [old_index_by_id[s.slot_id] for s in kept_slots]
    new_boundaries = adjust_boundaries_for_kept_indices(
        syllabified.boundaries, kept_old_indices, kept_slots=kept_slots
    )

    updated = syllabified.model_copy(
        update={
            "form_id": tgt_form_id,
            "slots": kept_slots,
            "boundaries": new_boundaries,
            "tones": tuple(new_tones),
        }
    )
    updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
    return updated, tuple(edges), changed


def apply_coda_tonogenesis(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    branch_id: str = "branch",
    event_id: str = "ev_tono_coda",
) -> TonogenesisResult:
    """Apply Stage-1 Haudricourt coda-driven tonogenesis across an entire lexicon."""
    tone_map = dict(inventory.tone_realization_map)
    stage1_defaults = build_stage1_tone_map(prosody_cfg, priors=priors, rng=rng)
    for k, v in stage1_defaults.items():
        tone_map.setdefault(k, v)

    out_forms: list[WordForm] = []
    all_edges: list[DerivationEdge] = []
    affected = 0
    edge_counter = 0

    for form in forms:
        new_form, edges, changed = apply_coda_tonogenesis_to_form(
            form,
            tone_map=tone_map,
            prosody_cfg=prosody_cfg,
            grammar=grammar,
            branch_id=branch_id,
            event_id=event_id,
            edge_counter_start=edge_counter,
        )
        out_forms.append(new_form)
        all_edges.extend(edges)
        edge_counter += len(edges)
        if changed:
            affected += 1

    # Recompute active inventory categories present across all forms + preserve onset laryngeals if still attested.
    present_segs = {canonicalize_bipa_token(s.symbol) for f in out_forms for s in f.slots}
    to_remove = [sym for sym in ("ʔ", "h") if sym in inventory.consonant_set and sym not in present_segs]
    new_cats = tuple(dict.fromkeys(("A", "B", "C", "D") + inventory.tone_categories))
    new_inv = inventory.with_updated_segments(remove=to_remove).with_tonal_state(
        is_tonal=True,
        tone_categories=new_cats,
        tone_realization_map=tone_map,
    )
    return TonogenesisResult(
        stage="coda_tonogenesis",
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(all_edges),
        affected_form_count=affected,
        details={
            "tone_categories": ",".join(new_cats),
            "removed_segments": ",".join(to_remove) if to_remove else None,
        },
    )


def apply_onset_registrogenesis_to_form(
    form: WordForm,
    *,
    tone_map: Mapping[str, str],
    prosody_cfg: ProsodyToneConfig,
    grammar: SyllabificationGrammar | None = None,
    aspirate_devoiced: bool = False,
    sonorant_pattern: Literal["low", "high"] = "low",
    branch_id: str = "branch",
    event_id: str = "ev_reg_onset",
    target_form_id: str | None = None,
    edge_counter_start: int = 0,
) -> tuple[WordForm, tuple[DerivationEdge, ...], bool]:
    """Apply Stage-2 Gedney onset voicing split / registrogenesis to a single ``WordForm``.

    - Splits each syllable's existing tone category ``X`` into ``X1`` (voiceless/high
      register) vs ``X2`` (voiced/low register), or initializes ``A1``/``A2`` on an
      atonal word so every syllable carries an explicit ``ToneAuto`` (Patch P3.4).
    - Devoices voiced obstruent onsets (``*b/*d/*g > p/t/k`` or ``pʰ/tʰ/kʰ``) and emits
      ``EdgeTag.TRANSPHON`` (onset -> nucleus & tone) plus ``EdgeTag.SUB`` (devoicing).
    """
    syllabified = syllabify_word(form, grammar=grammar, stress_system=prosody_cfg.stress_system)
    slot_by_id: dict[str, SegSlot] = {s.slot_id: s for s in syllabified.slots}
    tgt_form_id = target_form_id or form.form_id

    existing_by_nuc: dict[str, ToneAuto] = {
        t.docked_nucleus_slot_id: t
        for t in syllabified.tones
        if t.docked_nucleus_slot_id is not None
    }
    used_tone_ids: set[str] = {t.tone_id for t in syllabified.tones}

    updated_slot_symbols: dict[str, str] = {}
    new_tones: list[ToneAuto] = []
    edges: list[DerivationEdge] = []
    edge_idx = edge_counter_start
    changed = False

    def next_edge_id() -> str:
        nonlocal edge_idx
        eid = f"{event_id}_e{edge_idx:04d}"
        edge_idx += 1
        return eid

    for syl in syllabified.syllables:
        nuc_id = syl.nucleus_slot_ids[0]
        existing = existing_by_nuc.get(nuc_id)
        base_cat = existing.tone_category if (existing is not None and existing.tone_category) else "A"
        # Strip trailing 1/2 if already split so re-running stays clean.
        clean_base = base_cat[:-1] if (len(base_cat) >= 2 and base_cat[-1] in ("1", "2")) else base_cat

        # Classify onset voicing register.
        onset_slot = slot_by_id[syl.onset_slot_ids[0]] if syl.onset_slot_ids else None
        is_voiced_obstruent = False
        is_low_register = False

        if onset_slot is not None:
            fv = get_feature_vector(onset_slot.symbol)
            if fv["sonorant"] == "-" and fv["voice"] == "+":
                is_voiced_obstruent = True
                is_low_register = True
            elif fv["sonorant"] == "+" and fv["voice"] == "+":
                is_low_register = (sonorant_pattern == "low")
            else:
                is_low_register = False

        reg_suffix = "2" if is_low_register else "1"
        new_cat = f"{clean_base}{reg_suffix}"

        chao = tone_map.get(new_cat)
        if chao is None:
            fallback = DEFAULT_STAGE2_CHAO.get(new_cat, "²¹" if is_low_register else "⁵⁵")
            chao = fallback[0] if prosody_cfg.max_targets_per_tbu == 1 else fallback
        targets = _targets_for_category(new_cat, tone_map, max_targets=prosody_cfg.max_targets_per_tbu)

        if existing is not None:
            tone_id = existing.tone_id
        else:
            tone_id = f"t_{nuc_id}"
            suffix = 1
            while tone_id in used_tone_ids:
                tone_id = f"t_{nuc_id}_{suffix}"
                suffix += 1
            used_tone_ids.add(tone_id)
            changed = True

        new_tones.append(
            ToneAuto(
                tone_id=tone_id,
                targets=targets,
                docked_nucleus_slot_id=nuc_id,
                surface_chao=chao,
                tone_category=new_cat,
            )
        )

        if existing is None or existing.tone_category != new_cat or existing.surface_chao != chao:
            changed = True

        # Devoice voiced obstruent onset and emit TRANSPHON + SUB edges.
        if is_voiced_obstruent and onset_slot is not None:
            delta: dict[str, Literal["+", "-", "0"]] = {"voice": "-"}
            if aspirate_devoiced:
                delta["spread_glottis"] = "+"
            devoiced = apply_feature_delta(onset_slot.symbol, delta, allow_nearest_fallback=False)
            if devoiced is None and aspirate_devoiced:
                devoiced = apply_feature_delta(onset_slot.symbol, {"voice": "-"}, allow_nearest_fallback=True)
            elif devoiced is None:
                devoiced = apply_feature_delta(onset_slot.symbol, {"voice": "-"}, allow_nearest_fallback=True)

            edges.append(
                DerivationEdge(
                    edge_id=next_edge_id(),
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.TRANSPHON,
                    source_form_id=form.form_id,
                    target_form_id=tgt_form_id,
                    source_slot_ids=(onset_slot.slot_id,),
                    target_slot_ids=(nuc_id,),
                    source_tone_ids=(existing.tone_id,) if existing is not None else (),
                    target_tone_ids=(tone_id,),
                    note=f"voiced onset {onset_slot.symbol} -> register {new_cat} ({chao})",
                )
            )
            if devoiced is not None and devoiced != onset_slot.symbol:
                updated_slot_symbols[onset_slot.slot_id] = devoiced
                changed = True
                edges.append(
                    DerivationEdge(
                        edge_id=next_edge_id(),
                        branch_id=branch_id,
                        event_id=event_id,
                        tag=EdgeTag.SUB,
                        source_form_id=form.form_id,
                        target_form_id=tgt_form_id,
                        source_slot_ids=(onset_slot.slot_id,),
                        target_slot_ids=(onset_slot.slot_id,),
                        note=f"onset devoicing {onset_slot.symbol} > {devoiced}",
                    )
                )

    new_slots = tuple(
        s.model_copy(update={"symbol": updated_slot_symbols[s.slot_id]})
        if s.slot_id in updated_slot_symbols
        else s
        for s in syllabified.slots
    )
    updated = syllabified.model_copy(
        update={
            "form_id": tgt_form_id,
            "slots": new_slots,
            "tones": tuple(new_tones),
        }
    )
    updated = syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
    return updated, tuple(edges), changed


def apply_onset_registrogenesis(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    aspirate_devoiced: bool = False,
    sonorant_pattern: Literal["low", "high"] = "low",
    branch_id: str = "branch",
    event_id: str = "ev_reg_onset",
) -> TonogenesisResult:
    """Apply Stage-2 Gedney onset voicing neutralization & register split across a lexicon."""
    base_cats: list[str] = []
    for cat in inventory.tone_categories:
        clean = cat[:-1] if (len(cat) >= 2 and cat[-1] in ("1", "2")) else cat
        if clean not in base_cats:
            base_cats.append(clean)
    if not base_cats:
        base_cats = ["A"]

    split_map = build_stage2_tone_map(base_cats, prosody_cfg, priors=priors, rng=rng)
    # Prune obsolete Stage-1 base keys ("A".."D") now that every category has split to Stage-2 ("A1".."D2").
    tone_map = dict(split_map)

    out_forms: list[WordForm] = []
    all_edges: list[DerivationEdge] = []
    affected = 0
    edge_counter = 0

    for form in forms:
        new_form, edges, changed = apply_onset_registrogenesis_to_form(
            form,
            tone_map=tone_map,
            prosody_cfg=prosody_cfg,
            grammar=grammar,
            aspirate_devoiced=aspirate_devoiced,
            sonorant_pattern=sonorant_pattern,
            branch_id=branch_id,
            event_id=event_id,
            edge_counter_start=edge_counter,
        )
        out_forms.append(new_form)
        all_edges.extend(edges)
        edge_counter += len(edges)
        if changed:
            affected += 1

    # Recompute inventory segments (adding any newly created voiceless/aspirated stops, removing lost voiced ones).
    present_segs = {canonicalize_bipa_token(s.symbol) for f in out_forms for s in f.slots}
    added_segs = [s for s in present_segs if s not in inventory.segment_set]
    removed_segs = [
        c
        for c in inventory.consonants
        if c not in present_segs
        and get_feature_vector(c)["sonorant"] == "-"
        and get_feature_vector(c)["voice"] == "+"
    ]

    split_cats = tuple(dict.fromkeys(k for k in split_map))
    new_inv = inventory.with_updated_segments(add=added_segs, remove=removed_segs).with_tonal_state(
        is_tonal=True,
        tone_categories=split_cats,
        tone_realization_map=tone_map,
    )
    return TonogenesisResult(
        stage="onset_registrogenesis",
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(all_edges),
        affected_form_count=affected,
        details={
            "tone_categories": ",".join(split_cats),
            "aspirate_devoiced": aspirate_devoiced,
            "sonorant_pattern": sonorant_pattern,
        },
    )


def apply_tone_contour_drift(
    forms: Sequence[WordForm],
    inventory: PhonemeInventory,
    prosody_cfg: ProsodyToneConfig,
    priors: BundledPriors | None = None,
    rng: np.random.Generator | None = None,
    *,
    grammar: SyllabificationGrammar | None = None,
    merge_probability: float = 0.25,
    branch_id: str = "branch",
    event_id: str = "ev_tone_drift",
) -> TonogenesisResult:
    """Apply Stage-3 contour drift / flip-flop or tone-box merger on a tonal lineage."""
    if not inventory.is_tonal or not inventory.tone_categories:
        return TonogenesisResult(
            stage="contour_drift",
            forms=tuple(forms),
            inventory=inventory,
            edges=(),
            affected_form_count=0,
            details={"skipped": True},
        )

    local_rng = rng if rng is not None else np.random.default_rng(0)
    cats = list(inventory.tone_categories)
    tone_map = inventory.copy_tone_map()
    max_t = prosody_cfg.max_targets_per_tbu

    do_merge = len(cats) >= 3 and float(local_rng.random()) < merge_probability
    stage_name: Literal["contour_drift", "tone_merger"] = "tone_merger" if do_merge else "contour_drift"
    details: dict[str, str | int | float | bool | None] = {}

    if do_merge:
        # Merge two tone categories (e.g. B2 -> C2 or two random categories).
        pair_idx = local_rng.choice(len(cats), size=2, replace=False)
        src_cat = cats[int(pair_idx[0])]
        dst_cat = cats[int(pair_idx[1])]
        dst_chao = tone_map.get(dst_cat, "³³" if max_t >= 2 else "³")
        dst_targets = chao_to_targets(dst_chao, max_targets=max_t)
        remaining_cats = tuple(c for c in cats if c != src_cat)
        tone_map.pop(src_cat, None)
        details = {"merged_from": src_cat, "merged_into": dst_cat, "surface_chao": dst_chao}

        out_forms: list[WordForm] = []
        edges: list[DerivationEdge] = []
        affected = 0
        e_idx = 0

        for form in forms:
            form_changed = False
            new_tones: list[ToneAuto] = []
            for tone in form.tones:
                if tone.tone_category == src_cat:
                    form_changed = True
                    new_tones.append(
                        tone.model_copy(
                            update={
                                "tone_category": dst_cat,
                                "targets": dst_targets,
                                "surface_chao": dst_chao,
                            }
                        )
                    )
                    edges.append(
                        DerivationEdge(
                            edge_id=f"{event_id}_e{e_idx:04d}",
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.SUB,
                            source_form_id=form.form_id,
                            target_form_id=form.form_id,
                            source_tone_ids=(tone.tone_id,),
                            target_tone_ids=(tone.tone_id,),
                            note=f"tone-box merger {src_cat} > {dst_cat} ({dst_chao})",
                        )
                    )
                    e_idx += 1
                else:
                    new_tones.append(tone)
            if form_changed:
                affected += 1
                updated = form.model_copy(update={"tones": tuple(new_tones)})
                out_forms.append(
                    syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
                )
            else:
                out_forms.append(form)

        new_inv = inventory.with_tonal_state(
            is_tonal=True,
            tone_categories=remaining_cats,
            tone_realization_map=tone_map,
        )
        return TonogenesisResult(
            stage=stage_name,
            forms=tuple(out_forms),
            inventory=new_inv,
            edges=tuple(edges),
            affected_form_count=affected,
            details=details,
        )

    # Contour drift / flip-flop: keep tone_category identities distinct while mutating surface_chao.
    if len(cats) >= 2 and float(local_rng.random()) < 0.45:
        # Tone flip-flop: swap surface Chao contours between two categories!
        pair_idx = local_rng.choice(len(cats), size=2, replace=False)
        cat_a, cat_b = cats[int(pair_idx[0])], cats[int(pair_idx[1])]
        chao_a = tone_map.get(cat_a, "⁵⁵" if max_t >= 2 else "⁵")
        chao_b = tone_map.get(cat_b, "²¹" if max_t >= 2 else "¹")
        if chao_a == chao_b:
            chao_b = _sample_chao_for_role("falling", priors, local_rng, max_targets=max_t, exclude={chao_a})
        tone_map[cat_a] = chao_b
        tone_map[cat_b] = chao_a
        mutated_cats = {cat_a, cat_b}
        details = {"kind": "flip_flop", "cat_a": cat_a, "cat_b": cat_b, "new_a": chao_b, "new_b": chao_a}
    else:
        # Single-category contour shift to a distinct empirically weighted Chao contour.
        target_cat = cats[int(local_rng.integers(0, len(cats)))]
        old_chao = tone_map.get(target_cat, "³³" if max_t >= 2 else "³")
        used_chaos = set(tone_map.values())
        candidate_chaos: list[tuple[str, float]] = []
        if priors is not None:
            for chao, prob in sorted(priors.tonogenesis.chao_tone_probs.items()):
                if is_chao_tone_token(chao) and len(chao) <= max_t and chao not in used_chaos:
                    candidate_chaos.append((chao, float(prob)))
        if candidate_chaos:
            weights = np.array([w for _, w in candidate_chaos], dtype=float)
            probs = weights / weights.sum()
            new_chao = candidate_chaos[int(local_rng.choice(len(candidate_chaos), p=probs))][0]
        elif max_t == 1:
            unused_single = [c for c in _SINGLE_DIGIT_CHAO_TONES if c not in used_chaos]
            if unused_single:
                new_chao = unused_single[int(local_rng.integers(0, len(unused_single)))]
            else:
                alt_single = [c for c in _SINGLE_DIGIT_CHAO_TONES if c != old_chao]
                new_chao = alt_single[int(local_rng.integers(0, len(alt_single)))]
        else:
            new_chao = _sample_chao_for_role("rising", priors, local_rng, max_targets=max_t, exclude=used_chaos)
            if new_chao == old_chao:
                new_chao = "⁵¹" if old_chao != "⁵¹" else "³⁵"
        tone_map[target_cat] = new_chao
        mutated_cats = {target_cat}
        details = {"kind": "contour_shift", "category": target_cat, "old_chao": old_chao, "new_chao": new_chao}

    out_forms = []
    edges = []
    affected = 0
    e_idx = 0

    for form in forms:
        form_changed = False
        new_tones = []
        for tone in form.tones:
            if tone.tone_category in mutated_cats:
                new_chao = tone_map[tone.tone_category]
                new_targets = chao_to_targets(new_chao, max_targets=max_t)
                if tone.surface_chao != new_chao or tone.targets != new_targets:
                    form_changed = True
                    new_tones.append(
                        tone.model_copy(update={"surface_chao": new_chao, "targets": new_targets})
                    )
                    edges.append(
                        DerivationEdge(
                            edge_id=f"{event_id}_e{e_idx:04d}",
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.SUB,
                            source_form_id=form.form_id,
                            target_form_id=form.form_id,
                            source_tone_ids=(tone.tone_id,),
                            target_tone_ids=(tone.tone_id,),
                            note=f"contour drift {tone.tone_category}: {tone.surface_chao} > {new_chao}",
                        )
                    )
                    e_idx += 1
                    continue
            new_tones.append(tone)
        if form_changed:
            affected += 1
            updated = form.model_copy(update={"tones": tuple(new_tones)})
            out_forms.append(
                syllabify_word(updated, grammar=grammar, stress_system=prosody_cfg.stress_system)
            )
        else:
            out_forms.append(form)

    new_inv = inventory.with_tonal_state(
        is_tonal=True,
        tone_categories=tuple(cats),
        tone_realization_map=tone_map,
    )
    return TonogenesisResult(
        stage=stage_name,
        forms=tuple(out_forms),
        inventory=new_inv,
        edges=tuple(edges),
        affected_form_count=affected,
        details=details,
    )


def resolve_floating_tones_on_deletion(
    slots_before: Sequence[SegSlot],
    surviving_slots: Sequence[SegSlot],
    deleted_slot_ids: set[str] | frozenset[str],
    existing_tones: Sequence[ToneAuto],
    *,
    prosody_cfg: ProsodyToneConfig,
    tone_map: Mapping[str, str] | None = None,
    boundaries_before: Sequence[BoundarySlot] = (),
    respect_compound_boundary: bool = True,
    branch_id: str = "branch",
    event_id: str = "ev_redock",
    source_form_id: str = "src",
    target_form_id: str = "tgt",
    edge_counter_start: int = 0,
) -> tuple[tuple[ToneAuto, ...], tuple[DerivationEdge, ...]]:
    """Inter-syllabic Goldsmith Tonal Stability (``EdgeTag.REDOCK``) on TBU vowel deletion.

    Any ``ToneAuto`` whose ``docked_nucleus_slot_id`` was deleted becomes floating and
    redocks onto the adjacent surviving vowel nucleus **within the same ``+``-delimited
    prosodic-word domain** according to ``prosody_cfg.float_dock_direction``
    (``"left"`` or ``"right"``), preserving strict left-to-right temporal pitch order,
    capping at ``prosody_cfg.max_targets_per_tbu``, and emitting ``EdgeTag.REDOCK``.
    """
    if not existing_tones:
        return (), ()

    orig_pos: dict[str, int] = {s.slot_id: idx for idx, s in enumerate(slots_before)}
    surviving_ids = {s.slot_id for s in surviving_slots}

    # Map each original slot position to its `+`-delimited prosodic-word domain.
    compound_cuts = (
        {b.after_slot_index for b in boundaries_before if b.symbol == "+"}
        if respect_compound_boundary
        else set()
    )
    domain_of_pos: dict[int, int] = {}
    cur_dom = 0
    for idx in range(len(slots_before)):
        domain_of_pos[idx] = cur_dom
        if idx in compound_cuts:
            cur_dom += 1

    # Candidate host TBU slots: strictly surviving vowels (+syllabic) indexed by domain.
    surviving_vowels_by_domain: dict[int, list[tuple[int, str]]] = {}
    for s in surviving_slots:
        if s.slot_id in orig_pos and get_feature_vector(s.symbol)["syllabic"] == "+":
            pos = orig_pos[s.slot_id]
            dom = domain_of_pos.get(pos, 0)
            surviving_vowels_by_domain.setdefault(dom, []).append((pos, s.slot_id))
    for dom_hosts in surviving_vowels_by_domain.values():
        dom_hosts.sort(key=lambda item: item[0])

    kept_by_host: dict[str, ToneAuto] = {}
    unattached_kept: list[ToneAuto] = []
    floating: list[tuple[int, ToneAuto]] = []

    for tone in existing_tones:
        dock = tone.docked_nucleus_slot_id
        if dock is not None and dock in deleted_slot_ids:
            floating.append((orig_pos.get(dock, 0), tone))
        elif dock is not None and dock in surviving_ids:
            kept_by_host[dock] = tone
        elif dock is None:
            unattached_kept.append(tone)

    if not floating or not surviving_vowels_by_domain:
        ordered_kept = [kept_by_host[s.slot_id] for s in surviving_slots if s.slot_id in kept_by_host]
        return tuple(ordered_kept + unattached_kept), ()

    floating.sort(key=lambda item: item[0])
    max_t = prosody_cfg.max_targets_per_tbu
    tmap = tone_map or {}

    def realize_targets(targets: tuple[ToneLevel, ...]) -> str:
        seq_key = "".join(targets)
        if seq_key in tmap and is_chao_tone_token(tmap[seq_key]) and len(tmap[seq_key]) <= max_t:
            return tmap[seq_key]
        return realize_tone_autosegment(targets, max_targets=max_t)

    # First assign each floating tone to its domain-local host TBU so multiple
    # floating tones docking onto the same host combine in strict left-to-right order.
    assignments_by_host: dict[str, tuple[int, list[tuple[int, ToneAuto]]]] = {}
    for del_idx, fl_tone in floating:
        dom = domain_of_pos.get(del_idx, 0)
        dom_hosts = surviving_vowels_by_domain.get(dom, ())
        if not dom_hosts:
            continue
        left_hosts = [(pos, sid) for pos, sid in dom_hosts if pos < del_idx]
        right_hosts = [(pos, sid) for pos, sid in dom_hosts if pos > del_idx]

        chosen_host: tuple[int, str] | None = None
        if prosody_cfg.float_dock_direction == "left":
            if left_hosts:
                chosen_host = left_hosts[-1]
            elif right_hosts:
                chosen_host = right_hosts[0]
        else:
            if right_hosts:
                chosen_host = right_hosts[0]
            elif left_hosts:
                chosen_host = left_hosts[-1]

        if chosen_host is None:
            continue

        host_pos, host_slot_id = chosen_host
        if host_slot_id not in assignments_by_host:
            assignments_by_host[host_slot_id] = (host_pos, [])
        assignments_by_host[host_slot_id][1].append((del_idx, fl_tone))

    edges: list[DerivationEdge] = []
    edge_idx = edge_counter_start

    for host_slot_id, (host_pos, assigned_floats) in sorted(
        assignments_by_host.items(), key=lambda kv: kv[1][0]
    ):
        assigned_floats.sort(key=lambda item: item[0])
        left_floats = [(pos, fl) for pos, fl in assigned_floats if pos < host_pos]
        right_floats = [(pos, fl) for pos, fl in assigned_floats if pos > host_pos]
        existing_host_tone = kept_by_host.get(host_slot_id)

        combined: list[ToneLevel] = []
        for _, fl in left_floats:
            combined.extend(fl.targets)
        if existing_host_tone is not None:
            combined.extend(existing_host_tone.targets)
        for _, fl in right_floats:
            combined.extend(fl.targets)

        norm_targets = normalize_tone_targets(tuple(combined), max_targets=max_t)
        new_chao = realize_targets(norm_targets)

        if existing_host_tone is not None:
            contour_changed = (
                norm_targets != existing_host_tone.targets
                or new_chao != existing_host_tone.surface_chao
            )
            new_cat = (
                "REDOCKED"
                if contour_changed
                else (existing_host_tone.tone_category or "REDOCKED")
            )
            kept_by_host[host_slot_id] = existing_host_tone.model_copy(
                update={
                    "targets": norm_targets,
                    "surface_chao": new_chao,
                    "tone_category": new_cat,
                }
            )
            target_tone_id = existing_host_tone.tone_id
        else:
            primary_fl = assigned_floats[0][1]
            if len(assigned_floats) == 1 and primary_fl.surface_chao is not None and len(primary_fl.surface_chao) <= max_t:
                chao_out = primary_fl.surface_chao
                cat_out = primary_fl.tone_category
            else:
                chao_out = new_chao
                cat_out = "REDOCKED"
            kept_by_host[host_slot_id] = primary_fl.model_copy(
                update={
                    "docked_nucleus_slot_id": host_slot_id,
                    "targets": norm_targets,
                    "surface_chao": chao_out,
                    "tone_category": cat_out,
                }
            )
            target_tone_id = primary_fl.tone_id

        for _, fl_tone in assigned_floats:
            edges.append(
                DerivationEdge(
                    edge_id=f"{event_id}_r{edge_idx:04d}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.REDOCK,
                    source_form_id=source_form_id,
                    target_form_id=target_form_id,
                    source_slot_ids=(fl_tone.docked_nucleus_slot_id,) if fl_tone.docked_nucleus_slot_id else (),
                    target_slot_ids=(host_slot_id,),
                    source_tone_ids=(fl_tone.tone_id,),
                    target_tone_ids=(target_tone_id,),
                    note=f"Goldsmith floating tone {fl_tone.tone_id} redocked {prosody_cfg.float_dock_direction} onto {host_slot_id}",
                )
            )
            edge_idx += 1

    ordered_tones = [kept_by_host[s.slot_id] for s in surviving_slots if s.slot_id in kept_by_host]
    return tuple(ordered_tones + unattached_kept), tuple(edges)


__all__ = [
    "DEFAULT_STAGE1_CHAO",
    "DEFAULT_STAGE1_TARGETS",
    "DEFAULT_STAGE2_CHAO",
    "DEFAULT_STAGE2_TARGETS",
    "TonogenesisResult",
    "adjust_boundaries_for_kept_indices",
    "apply_coda_tonogenesis",
    "apply_coda_tonogenesis_to_form",
    "apply_onset_registrogenesis",
    "apply_onset_registrogenesis_to_form",
    "apply_tone_contour_drift",
    "build_stage1_tone_map",
    "build_stage2_tone_map",
    "chao_to_targets",
    "initialize_system_wide_tones",
    "resolve_floating_tones_on_deletion",
]
