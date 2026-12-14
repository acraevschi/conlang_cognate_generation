"""Full 4–6-cell inflectional paradigms, Kuryłowicz/Mańczak leveling, and citation-cell shifts.

Supports all three morphological typologies in ``MorphologyProfile``:
- ``ISOLATING``: 1 cell (``"citation"``) bare stems for every part of speech.
- ``AGGLUTINATIVE``: 4–6 noun/verb cells with transparent ``-``-bounded affixes
  carrying consistent class-wide affix ``etymon_id``s (1–2 cells for adjectives/function).
- ``FUSIONAL``: 4–6 noun/verb cells with short ``-V``/``-VC``/``-C`` endings capable
  of early boundary fusion and feature-algebraic stem-vowel metaphony.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any, Final, Literal

import numpy as np
from pydantic import Field, model_validator

from conlang_cognate_generation.lexicon.initializer import (
    ConceptProfile,
    InitializedProtoLexicon,
    SyllabifyFn,
    generate_phonotactic_segments,
    sanitize_id_fragment,
)
from conlang_cognate_generation.phonology.features import (
    FeatureValue,
    apply_feature_delta,
    canonicalize_bipa_token,
    feature_distance,
    get_feature_vector,
    is_chao_tone_token,
    parse_chao_tone,
    validate_bipa_token,
)
from conlang_cognate_generation.phonology.prosody import chao_to_targets
from conlang_cognate_generation.phonology.syllable import syllabify_word
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    MorphologyProfile,
    NonEmptyStr,
    PartOfSpeech,
    SynthPhyloModel,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import MorphologyConfig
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
    ToneLevelVal,
    WordForm,
)

NOUN_CELL_SPECS: Final[tuple[tuple[str, tuple[str, ...], bool], ...]] = (
    ("nom_sg", ("NOM", "SG"), True),
    ("acc_sg", ("ACC", "SG"), False),
    ("gen_sg", ("GEN", "SG"), False),
    ("loc_sg", ("LOC", "SG"), False),
    ("nom_pl", ("NOM", "PL"), False),
    ("obl_pl", ("OBL", "PL"), False),
)

VERB_CELL_SPECS: Final[tuple[tuple[str, tuple[str, ...], bool], ...]] = (
    ("prs_3sg", ("PRS", "3SG"), True),
    ("prs_1sg", ("PRS", "1SG"), False),
    ("pst_3sg", ("PST", "3SG"), False),
    ("pfv", ("PFV",), False),
    ("imp_2sg", ("IMP", "2SG"), False),
    ("ptcp", ("PTCP",), False),
)

ADJECTIVE_CELL_SPECS: Final[tuple[tuple[str, tuple[str, ...], bool], ...]] = (
    ("pred", ("PRED",), True),
    ("attr", ("ATTR",), False),
)

FUNCTION_CELL_SPECS: Final[tuple[tuple[str, tuple[str, ...], bool], ...]] = (
    ("citation", ("CIT",), True),
)

_METAPHONY_DELTAS: Final[dict[str, dict[str, FeatureValue]]] = {
    "front": {"back": "-"},
    "raise": {"high": "+", "low": "-"},
    "round": {"round": "+"},
}


class ParadigmAffixSpec(SynthPhyloModel):
    """Specification of one paradigm cell's inflectional affix and fusional effects."""

    cell_id: NonEmptyStr
    features: tuple[NonEmptyStr, ...] = ()
    is_citation: bool = False
    role: MorphRole = MorphRole.SUFFIX
    etymon_id: NonEmptyStr
    segments: tuple[NonEmptyStr, ...] = ()
    tone_targets: tuple[ToneLevelVal, ...] | None = None
    surface_chao: NonEmptyStr | None = None
    tone_category: NonEmptyStr | None = None
    fusional_metaphony: Literal["none", "front", "raise", "round"] = "none"
    early_fuse: bool = False


class ParadigmTemplate(SynthPhyloModel):
    """Reusable POS-level paradigm template shared across lexemes of one inflectional class."""

    template_id: NonEmptyStr
    profile: MorphologyProfile
    pos: PartOfSpeech
    class_id: NonEmptyStr = "cls_major"
    citation_cell_id: NonEmptyStr
    cells: tuple[ParadigmAffixSpec, ...] = Field(min_length=1, max_length=6)


class ParadigmTemplateSet(SynthPhyloModel):
    """Complete POS-keyed set of active paradigm templates for one variety/lineage."""

    profile: MorphologyProfile
    templates: dict[PartOfSpeech, ParadigmTemplate]
    class_templates: dict[PartOfSpeech, tuple[ParadigmTemplate, ...]] = Field(default_factory=dict)
    affix_tone_policy: AffixTonePolicy = AffixTonePolicy.TONELESS

    @model_validator(mode="after")
    def _sync_class_templates(self) -> ParadigmTemplateSet:
        synced_templates = dict(self.templates)
        synced_classes: dict[PartOfSpeech, tuple[ParadigmTemplate, ...]] = {}

        all_pos = tuple(dict.fromkeys((*self.templates.keys(), *self.class_templates.keys())))
        for pos in all_pos:
            raw_cls = self.class_templates.get(pos)
            primary = synced_templates.get(pos)
            if raw_cls:
                cls_ids = [t.class_id for t in raw_cls]
                if len(cls_ids) != len(set(cls_ids)):
                    raise ValueError(
                        f"ParadigmTemplateSet.class_templates[{pos.value!r}] contains duplicate class_id values"
                    )
                if primary is None:
                    synced_templates[pos] = raw_cls[0]
                    synced_classes[pos] = tuple(raw_cls)
                elif raw_cls[0] == primary:
                    synced_classes[pos] = tuple(raw_cls)
                else:
                    rest = tuple(t for t in raw_cls if t.class_id != primary.class_id)
                    synced_classes[pos] = (primary,) + rest
            elif primary is not None:
                synced_classes[pos] = (primary,)

        object.__setattr__(self, "templates", synced_templates)
        object.__setattr__(self, "class_templates", synced_classes)
        return self

    def for_pos(self, pos: PartOfSpeech) -> ParadigmTemplate:
        """Return the primary productive ``ParadigmTemplate`` for ``pos``."""
        return self.templates[pos]

    def classes_for_pos(self, pos: PartOfSpeech) -> tuple[ParadigmTemplate, ...]:
        """Return all inflectional-class ``ParadigmTemplate``s configured for ``pos``."""
        return self.class_templates.get(pos, (self.templates[pos],))

    def for_pos_and_class(
        self,
        pos: PartOfSpeech,
        class_id: str | None = None,
    ) -> ParadigmTemplate:
        """Return the ``ParadigmTemplate`` for ``(pos, class_id)``, falling back to ``for_pos(pos)``."""
        if class_id is not None:
            for tmpl in self.classes_for_pos(pos):
                if tmpl.class_id == class_id:
                    return tmpl
        return self.templates[pos]


class ParadigmEvolutionResult(SynthPhyloModel):
    """Result bundle returned by analogical leveling or citation-cell shift operations."""

    lexemes: dict[NonEmptyStr, LexemeEntry]
    edges: tuple[DerivationEdge, ...] = ()
    events: tuple[SimulationEventTruth, ...] = ()
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()


def _sample_distinct_affix_segments(
    skeletons: Sequence[str],
    consonants: Sequence[str],
    vowels: Sequence[str],
    used_affixes: set[tuple[str, ...]],
    rng: np.random.Generator,
    *,
    priors: BundledPriors | None = None,
) -> tuple[str, ...]:
    """Sample a phonotactically weighted affix avoiding collisions with ``used_affixes``."""
    phonotactic = priors.phonotactic if priors is not None else None
    for _ in range(64):
        skel = skeletons[int(rng.integers(0, len(skeletons)))]
        segs = generate_phonotactic_segments(
            skel,
            consonants,
            vowels,
            rng,
            phonotactic=phonotactic,
        )
        if segs not in used_affixes:
            used_affixes.add(segs)
            return segs
    # Fallback lengthen to CV first (stays length <= 2 for fusional classes), then CVC.
    for fallback_skel in ("CV", "CVC"):
        for _ in range(64):
            segs = generate_phonotactic_segments(
                fallback_skel, consonants, vowels, rng, phonotactic=None
            )
            if segs not in used_affixes:
                used_affixes.add(segs)
                return segs
    segs = generate_phonotactic_segments("CV", consonants, vowels, rng, phonotactic=None)
    used_affixes.add(segs)
    return segs


_AFFIX_LEVEL_CHAO: Final[dict[ToneLevelVal, str]] = {"H": "⁵", "M": "³", "L": "¹"}


def _pick_level_tone_for_target(
    desired_target: ToneLevelVal,
    smooth_cats: Sequence[str],
    tone_realization_map: Mapping[str, str],
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
) -> tuple[tuple[ToneLevelVal, ...], str, str | None]:
    """Select a level tone category matching ``desired_target``, else a single-digit Chao level."""
    for cat in smooth_cats:
        chao = tone_realization_map[cat]
        tgts: tuple[ToneLevelVal, ...] = (
            tone_targets_map[cat]
            if tone_targets_map is not None and cat in tone_targets_map
            else (chao_to_targets(chao) if is_chao_tone_token(chao) else ("M",))
        )
        if tgts == (desired_target,):
            return tgts, chao, cat
    return (desired_target,), _AFFIX_LEVEL_CHAO[desired_target], None


def _adjacent_stem_edge_target(
    stem_form: WordForm | None,
    affix_role: MorphRole,
) -> ToneLevelVal | None:
    """Return the adjacent stem syllable's pitch target (``targets[0]`` for prefix, ``targets[-1]`` for suffix)."""
    if stem_form is None or not stem_form.tones:
        return None
    slot_pos = {s.slot_id: idx for idx, s in enumerate(stem_form.slots)}
    docked_tones = [
        (slot_pos[t.docked_nucleus_slot_id], t)
        for t in stem_form.tones
        if t.docked_nucleus_slot_id is not None and t.docked_nucleus_slot_id in slot_pos and t.targets
    ]
    if not docked_tones:
        return None
    docked_tones.sort(key=lambda pair: pair[0])
    if affix_role is MorphRole.PREFIX:
        return docked_tones[0][1].targets[0]
    return docked_tones[-1][1].targets[-1]


def resolve_policy_affix_tone(
    *,
    affix_policy: AffixTonePolicy,
    tone_realization_map: Mapping[str, str] | None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    stem_form: WordForm | None = None,
    affix_role: MorphRole = MorphRole.SUFFIX,
    checked_tone_categories: Sequence[str] = (),
) -> tuple[tuple[ToneLevelVal, ...] | None, str | None, str | None]:
    """Deterministically resolve an affix's ``(targets, surface_chao, tone_category)`` per ``AffixTonePolicy``."""
    if not tone_realization_map or affix_policy is AffixTonePolicy.TONELESS:
        return None, None, None

    all_cats = tuple(sorted(tone_realization_map))
    checked_set = set(checked_tone_categories) & set(all_cats)
    smooth_cats = tuple(c for c in all_cats if c not in checked_set) or all_cats

    if affix_policy is AffixTonePolicy.DEFAULT_LOW:
        def _low_level_key(cat: str) -> tuple[int, float, int, str]:
            chao = tone_realization_map[cat]
            lvls = parse_chao_tone(chao) if is_chao_tone_token(chao) else (3,)
            is_non_level = 0 if len(set(lvls)) <= 1 else 1
            mean_lvl = sum(lvls) / float(len(lvls))
            span = max(lvls) - min(lvls)
            return (is_non_level, mean_lvl, span, cat)

        best_cat = min(smooth_cats, key=_low_level_key)
        chao = tone_realization_map[best_cat]
        targets: tuple[ToneLevelVal, ...] = (
            tone_targets_map[best_cat]
            if tone_targets_map is not None and best_cat in tone_targets_map
            else (chao_to_targets(chao) if is_chao_tone_token(chao) else ("L",))
        )
        return targets, chao, best_cat

    edge_target = _adjacent_stem_edge_target(stem_form, affix_role)
    if affix_policy is AffixTonePolicy.STEM_SPREAD:
        if edge_target is None:
            return None, None, None
        return _pick_level_tone_for_target(
            edge_target, smooth_cats, tone_realization_map, tone_targets_map
        )

    # AffixTonePolicy.POLAR
    if stem_form is None:
        return None, None, None
    desired: ToneLevelVal = "L" if edge_target == "H" else "H"
    return _pick_level_tone_for_target(
        desired, smooth_cats, tone_realization_map, tone_targets_map
    )


def _pick_optional_affix_tone(
    segments: Sequence[str],
    tone_realization_map: Mapping[str, str] | None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    rng: np.random.Generator | None = None,
    *,
    affix_tone_policy: AffixTonePolicy | None = None,
    checked_tone_categories: Sequence[str] = (),
) -> tuple[tuple[ToneLevelVal, ...] | None, str | None, str | None]:
    """Deterministically resolve static template tone for a vocalic affix via ``AffixTonePolicy``."""
    _ = rng
    if not tone_realization_map or not segments:
        return None, None, None
    has_vowel = any(get_feature_vector(s)["syllabic"] == "+" for s in segments)
    if not has_vowel:
        return None, None, None
    policy = affix_tone_policy if affix_tone_policy is not None else AffixTonePolicy.TONELESS
    # STEM_SPREAD and POLAR depend on each word's adjacent stem edge and are resolved in inflect_stem().
    if policy is not AffixTonePolicy.DEFAULT_LOW:
        return None, None, None
    return resolve_policy_affix_tone(
        affix_policy=AffixTonePolicy.DEFAULT_LOW,
        tone_realization_map=tone_realization_map,
        tone_targets_map=tone_targets_map,
        checked_tone_categories=checked_tone_categories,
    )


def build_paradigm_templates(
    morphology_config: MorphologyConfig,
    consonants: Sequence[str],
    vowels: Sequence[str],
    rng: np.random.Generator,
    *,
    priors: BundledPriors | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    inventory: Any | None = None,
) -> ParadigmTemplateSet:
    """Build POS-level ``ParadigmTemplate``s calibrated to ``MorphologyConfig``."""
    profile = morphology_config.profile
    clean_c = tuple(dict.fromkeys(validate_bipa_token(c) for c in consonants))
    clean_v = tuple(dict.fromkeys(validate_bipa_token(v) for v in vowels))

    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    if affix_tone_policy is not None:
        eff_policy = affix_tone_policy
    elif inventory is not None:
        eff_policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
    else:
        eff_policy = AffixTonePolicy.TONELESS
    eff_checked = (
        tuple(getattr(inventory, "checked_tone_categories", ()) or ())
        if inventory is not None
        else ()
    )

    templates: dict[PartOfSpeech, ParadigmTemplate] = {}
    class_templates: dict[PartOfSpeech, tuple[ParadigmTemplate, ...]] = {}

    if profile is MorphologyProfile.ISOLATING:
        for pos in PartOfSpeech:
            cell_spec = ParadigmAffixSpec(
                cell_id="citation",
                features=("CIT",),
                is_citation=True,
                role=MorphRole.SUFFIX,
                etymon_id=f"ETY_AFFIX_{pos.value.upper()}_citation",
                segments=(),
            )
            tmpl = ParadigmTemplate(
                template_id=f"TMPL_ISO_{pos.value.upper()}",
                profile=profile,
                pos=pos,
                class_id="cls_major",
                citation_cell_id="citation",
                cells=(cell_spec,),
            )
            templates[pos] = tmpl
            class_templates[pos] = (tmpl,)
        return ParadigmTemplateSet(
            profile=profile,
            templates=templates,
            class_templates=class_templates,
            affix_tone_policy=eff_policy if eff_tone_map else AffixTonePolicy.TONELESS,
        )

    pos_cell_plans: dict[PartOfSpeech, tuple[tuple[str, tuple[str, ...], bool], ...]] = {
        PartOfSpeech.NOUN: NOUN_CELL_SPECS[: morphology_config.noun_paradigm_cells],
        PartOfSpeech.VERB: VERB_CELL_SPECS[: morphology_config.verb_paradigm_cells],
        PartOfSpeech.ADJECTIVE: ADJECTIVE_CELL_SPECS,
        PartOfSpeech.FUNCTION: FUNCTION_CELL_SPECS,
    }
    configured_classes = max(1, min(3, int(getattr(morphology_config, "num_inflectional_classes", 1))))
    all_class_ids: Final[tuple[str, ...]] = ("cls_major", "cls_minor", "cls_archaic")
    metaphony_choices: Final[tuple[Literal["front", "raise", "round"], ...]] = (
        "front",
        "raise",
        "round",
    )

    for pos, raw_cells in pos_cell_plans.items():
        n_cls_pos = (
            configured_classes
            if pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB)
            else 1
        )
        pos_class_ids = all_class_ids[:n_cls_pos]
        # Share used_affixes across classes of the same POS so cls_minor / cls_archaic
        # receive distinct non-colliding affixes relative to cls_major.
        used_affixes: set[tuple[str, ...]] = set()
        pos_templates: list[ParadigmTemplate] = []
        citation_cell_id = raw_cells[0][0]

        for cls_id in pos_class_ids:
            is_archaic = cls_id == "cls_archaic"
            is_minor = cls_id == "cls_minor"
            cell_specs: list[ParadigmAffixSpec] = []

            for cell_idx, (cell_id, features, is_citation) in enumerate(raw_cells):
                affix_etymon = f"ETY_AFFIX_{pos.value.upper()}_{cell_id}"

                if pos is PartOfSpeech.FUNCTION:
                    cell_specs.append(
                        ParadigmAffixSpec(
                            cell_id=cell_id,
                            features=features,
                            is_citation=True,
                            role=MorphRole.SUFFIX,
                            etymon_id=affix_etymon,
                            segments=(),
                        )
                    )
                    continue

                if profile is MorphologyProfile.AGGLUTINATIVE and not is_archaic:
                    if is_citation:
                        segs: tuple[str, ...] = ()
                        role = MorphRole.SUFFIX
                    else:
                        # Transparent CV / VC / CVC agglutinative affixes; occasional verb prefix.
                        if pos is PartOfSpeech.VERB and cell_id in ("pfv", "pst_3sg") and float(rng.random()) < 0.25:
                            role = MorphRole.PREFIX
                            skels = ("CV", "V")
                        else:
                            role = MorphRole.SUFFIX
                            skels = ("CV", "VC", "CVC", "V")
                        segs = _sample_distinct_affix_segments(
                            skels, clean_c, clean_v, used_affixes, rng, priors=priors
                        )
                    t_targets, t_chao, t_cat = _pick_optional_affix_tone(
                        segs,
                        eff_tone_map,
                        tone_targets_map,
                        rng,
                        affix_tone_policy=eff_policy,
                        checked_tone_categories=eff_checked,
                    )
                    cell_specs.append(
                        ParadigmAffixSpec(
                            cell_id=cell_id,
                            features=features,
                            is_citation=is_citation,
                            role=role,
                            etymon_id=affix_etymon,
                            segments=segs,
                            tone_targets=t_targets,
                            surface_chao=t_chao,
                            tone_category=t_cat,
                            fusional_metaphony="none",
                            early_fuse=False,
                        )
                    )
                else:
                    # FUSIONAL profile (all classes) or AGGLUTINATIVE cls_archaic:
                    # short -V / -VC / -C endings with stem-vowel metaphony & early fusion.
                    role = MorphRole.SUFFIX
                    if is_citation and (
                        pos is PartOfSpeech.ADJECTIVE
                        or (profile is MorphologyProfile.AGGLUTINATIVE and is_archaic)
                    ):
                        segs = ()
                        metaphony: Literal["none", "front", "raise", "round"] = "none"
                        early_fuse = False
                    elif is_citation:
                        # Short fusional citation ending (e.g. Latin -s / -a / -t).
                        cit_skels = ("V", "C") if is_archaic else ("V", "C", "VC")
                        segs = _sample_distinct_affix_segments(
                            cit_skels, clean_c, clean_v, used_affixes, rng, priors=priors
                        )
                        metaphony = "none"
                        early_fuse = False
                    else:
                        obl_skels = (
                            ("V", "C")
                            if (is_archaic and profile is MorphologyProfile.FUSIONAL)
                            else ("V", "VC", "C")
                        )
                        segs = _sample_distinct_affix_segments(
                            obl_skels, clean_c, clean_v, used_affixes, rng, priors=priors
                        )
                        metaphony_prob = 0.70 if is_archaic else (0.40 if is_minor else 0.35)
                        if float(rng.random()) < metaphony_prob:
                            metaphony = metaphony_choices[int(rng.integers(0, len(metaphony_choices)))]
                        else:
                            metaphony = "none"
                        fuse_prob = (
                            (0.60 if profile is MorphologyProfile.FUSIONAL else 0.50)
                            if is_archaic
                            else (0.30 if is_minor else 0.25)
                        )
                        early_fuse = cell_idx >= 2 and float(rng.random()) < fuse_prob

                    t_targets, t_chao, t_cat = _pick_optional_affix_tone(
                        segs,
                        eff_tone_map,
                        tone_targets_map,
                        rng,
                        affix_tone_policy=eff_policy,
                        checked_tone_categories=eff_checked,
                    )
                    cell_specs.append(
                        ParadigmAffixSpec(
                            cell_id=cell_id,
                            features=features,
                            is_citation=is_citation,
                            role=role,
                            etymon_id=affix_etymon,
                            segments=segs,
                            tone_targets=t_targets,
                            surface_chao=t_chao,
                            tone_category=t_cat,
                            fusional_metaphony=metaphony,
                            early_fuse=early_fuse,
                        )
                    )

            # Guarantee cls_archaic exhibits genuine archaic fusional irregular traits
            # (at least one metaphony cell and at least one early-fused oblique cell when >= 3 cells).
            if is_archaic and len(cell_specs) >= 2:
                non_cit_indices = [i for i, c in enumerate(cell_specs) if not c.is_citation]
                if non_cit_indices and not any(
                    cell_specs[i].fusional_metaphony != "none" for i in non_cit_indices
                ):
                    pick_i = non_cit_indices[int(rng.integers(0, len(non_cit_indices)))]
                    pick_meta = metaphony_choices[int(rng.integers(0, len(metaphony_choices)))]
                    cell_specs[pick_i] = cell_specs[pick_i].model_copy(
                        update={"fusional_metaphony": pick_meta}
                    )
                deep_indices = [i for i in non_cit_indices if i >= 2]
                if deep_indices and not any(cell_specs[i].early_fuse for i in deep_indices):
                    pick_f = deep_indices[int(rng.integers(0, len(deep_indices)))]
                    cell_specs[pick_f] = cell_specs[pick_f].model_copy(update={"early_fuse": True})

            tmpl_id = (
                f"TMPL_{profile.value.upper()}_{pos.value.upper()}"
                if cls_id == "cls_major"
                else f"TMPL_{profile.value.upper()}_{pos.value.upper()}_{cls_id.upper()}"
            )
            pos_templates.append(
                ParadigmTemplate(
                    template_id=tmpl_id,
                    profile=profile,
                    pos=pos,
                    class_id=cls_id,
                    citation_cell_id=citation_cell_id,
                    cells=tuple(cell_specs),
                )
            )

        class_templates[pos] = tuple(pos_templates)
        templates[pos] = pos_templates[0]

    return ParadigmTemplateSet(
        profile=profile,
        templates=templates,
        class_templates=class_templates,
        affix_tone_policy=eff_policy if eff_tone_map else AffixTonePolicy.TONELESS,
    )


def _nativize_affix_segment_to_inventory(
    symbol: str,
    inv_set: set[str],
    inv_consonants: tuple[str, ...],
    inv_vowels: tuple[str, ...],
    inv_all: tuple[str, ...],
) -> str:
    """Map an out-of-inventory affix segment to the nearest live same-syllabicity segment.

    Uses articulatory ``feature_distance`` with deterministic lexicographic tie-breaking
    so extinct proto-segments are never resurrected by descendant replacements or loans.
    """
    canon = canonicalize_bipa_token(symbol)
    if not inv_set or canon in inv_set:
        return canon
    is_v = get_feature_vector(canon)["syllabic"] == "+"
    pool = inv_vowels if (is_v and inv_vowels) else (inv_consonants if (not is_v and inv_consonants) else inv_all)
    return min(pool, key=lambda cand: (feature_distance(canon, cand), cand))


def adapt_paradigm_templates_to_inventory(
    templates: ParadigmTemplateSet,
    inventory: Any,
    *,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
) -> ParadigmTemplateSet:
    """Synchronize inflectional affix segments and tones to a lineage's live ``inventory``.

    Nativizes any out-of-inventory segment in ``ParadigmAffixSpec.segments`` to the
    nearest live same-syllabicity segment (by articulatory feature distance, tie-broken
    lexicographically) so descendant lexical replacements and borrowings never resurrect
    extinct proto-segments, and updates affix tone specs when a lineage gains, drifts,
    or loses tone.
    """
    is_tonal = bool(getattr(inventory, "is_tonal", False))
    tone_map = dict(getattr(inventory, "tone_realization_map", {}) or {})
    policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
    checked_cats = tuple(getattr(inventory, "checked_tone_categories", ()) or ())

    inv_cons = tuple(
        sorted(
            {
                canonicalize_bipa_token(s)
                for s in (getattr(inventory, "consonants", ()) or ())
            }
        )
    )
    inv_vows = tuple(
        sorted(
            {
                canonicalize_bipa_token(s)
                for s in (getattr(inventory, "vowels", ()) or ())
            }
        )
    )
    inv_all = tuple(sorted(set(inv_cons) | set(inv_vows)))
    inv_set = set(inv_all)

    if not is_tonal or not tone_map:
        eff_policy = AffixTonePolicy.TONELESS
        default_spec: tuple[tuple[ToneLevelVal, ...] | None, str | None, str | None] = (
            None,
            None,
            None,
        )
    else:
        eff_policy = policy
        if eff_policy is AffixTonePolicy.DEFAULT_LOW:
            default_spec = resolve_policy_affix_tone(
                affix_policy=AffixTonePolicy.DEFAULT_LOW,
                tone_realization_map=tone_map,
                tone_targets_map=tone_targets_map,
                checked_tone_categories=checked_cats,
            )
        else:
            # TONELESS keeps affixes toneless; STEM_SPREAD and POLAR resolve dynamically per stem.
            default_spec = (None, None, None)

    def _adapt_single_template(tmpl: ParadigmTemplate) -> ParadigmTemplate:
        new_cells: list[ParadigmAffixSpec] = []
        for cell in tmpl.cells:
            adapted_segs = (
                tuple(
                    _nativize_affix_segment_to_inventory(
                        s, inv_set, inv_cons, inv_vows, inv_all
                    )
                    for s in cell.segments
                )
                if (inv_set and cell.segments)
                else cell.segments
            )
            has_vowel = bool(adapted_segs) and any(
                get_feature_vector(s)["syllabic"] == "+" for s in adapted_segs
            )
            if has_vowel and default_spec[1] is not None:
                t_targets, t_chao, t_cat = default_spec
            else:
                t_targets, t_chao, t_cat = None, None, None
            new_cells.append(
                cell.model_copy(
                    update={
                        "segments": adapted_segs,
                        "tone_targets": t_targets,
                        "surface_chao": t_chao,
                        "tone_category": t_cat,
                    }
                )
            )
        return tmpl.model_copy(update={"cells": tuple(new_cells)})

    new_templates: dict[PartOfSpeech, ParadigmTemplate] = {}
    new_class_templates: dict[PartOfSpeech, tuple[ParadigmTemplate, ...]] = {}
    for pos in templates.templates:
        adapted_classes = tuple(_adapt_single_template(t) for t in templates.classes_for_pos(pos))
        new_class_templates[pos] = adapted_classes
        new_templates[pos] = adapted_classes[0]

    return ParadigmTemplateSet(
        profile=templates.profile,
        templates=new_templates,
        class_templates=new_class_templates,
        affix_tone_policy=eff_policy,
    )


def _apply_fusional_metaphony_to_slots(
    slots: list[SegSlot],
    metaphony: Literal["none", "front", "raise", "round"],
    available_vowels: Sequence[str] | None,
) -> list[SegSlot]:
    """Apply feature-algebraic stem-vowel metaphony to the last vowel slot if valid."""
    if metaphony == "none" or not available_vowels:
        return slots
    delta = _METAPHONY_DELTAS[metaphony]
    vowel_inv = tuple(
        dict.fromkeys(
            canon
            for v in available_vowels
            if get_feature_vector(canon := canonicalize_bipa_token(v))["syllabic"] == "+"
        )
    )
    if not vowel_inv:
        return slots
    for idx in range(len(slots) - 1, -1, -1):
        sym = slots[idx].symbol
        sym_fv = get_feature_vector(sym)
        if sym_fv["syllabic"] == "+":
            if sym_fv.matches(delta):
                return slots
            eligible_vowels = tuple(
                v for v in vowel_inv if v != sym and get_feature_vector(v).matches(delta)
            )
            if not eligible_vowels:
                return slots
            shifted = apply_feature_delta(
                sym,
                delta,
                allow_nearest_fallback=True,
                target_inventory=eligible_vowels,
            )
            if shifted is not None and shifted != sym:
                updated = list(slots)
                updated[idx] = slots[idx].model_copy(update={"symbol": shifted})
                return updated
            return slots
    return slots


def inflect_stem(
    stem_form: WordForm,
    template: ParadigmTemplate,
    *,
    variety_id: str | None = None,
    concept_id: str | None = None,
    form_id_prefix: str | None = None,
    available_vowels: Sequence[str] | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    inventory: Any | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> InflectionalParadigm:
    """Inflect a stem ``WordForm`` across every cell of ``template``."""
    target_variety = validate_safe_identifier(
        variety_id if variety_id is not None else stem_form.variety_id,
        field_name="variety_id",
    )
    target_concept = validate_safe_identifier(
        concept_id if concept_id is not None else stem_form.concept_id,
        field_name="concept_id",
    )
    base_prefix = (
        sanitize_id_fragment(form_id_prefix)
        if form_id_prefix is not None
        else f"F_{sanitize_id_fragment(target_variety)}_{sanitize_id_fragment(target_concept)}"
    )

    eff_policy = affix_tone_policy
    if eff_policy is None and inventory is not None:
        eff_policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    eff_checked = tuple(checked_tone_categories)
    if not eff_checked and inventory is not None:
        eff_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())

    cells: list[ParadigmCell] = []
    for cell_spec in template.cells:
        cell_frag = sanitize_id_fragment(cell_spec.cell_id)
        cell_form_id = validate_safe_identifier(f"{base_prefix}_{cell_frag}", field_name="form_id")

        # Clone stem morphs, slots, boundaries, tones with cell-unique IDs.
        morph_id_map: dict[str, str] = {}
        cloned_morphs: list[Morph] = []
        for m_idx, m in enumerate(stem_form.morphs):
            new_mid = f"M_{cell_form_id}_{m_idx}"
            morph_id_map[m.morph_id] = new_mid
            cloned_morphs.append(m.model_copy(update={"morph_id": new_mid}))

        slot_id_map: dict[str, str] = {}
        cloned_stem_slots: list[SegSlot] = []
        for s_idx, slot in enumerate(stem_form.slots):
            new_sid = f"S_{cell_form_id}_stem_{s_idx}"
            slot_id_map[slot.slot_id] = new_sid
            cloned_stem_slots.append(
                slot.model_copy(
                    update={
                        "slot_id": new_sid,
                        "morph_id": morph_id_map[slot.morph_id],
                    }
                )
            )

        if cell_spec.fusional_metaphony != "none":
            cloned_stem_slots = _apply_fusional_metaphony_to_slots(
                cloned_stem_slots,
                cell_spec.fusional_metaphony,
                available_vowels,
            )

        cloned_boundaries: list[BoundarySlot] = []
        for b_idx, b in enumerate(stem_form.boundaries):
            cloned_boundaries.append(
                BoundarySlot(
                    boundary_id=f"B_{cell_form_id}_stem_{b_idx}",
                    symbol=b.symbol,
                    after_slot_index=b.after_slot_index,
                    left_morph_id=morph_id_map[b.left_morph_id],
                    right_morph_id=morph_id_map[b.right_morph_id],
                )
            )

        cloned_tones: list[ToneAuto] = []
        for t_idx, tone in enumerate(stem_form.tones):
            docked = (
                slot_id_map[tone.docked_nucleus_slot_id]
                if tone.docked_nucleus_slot_id is not None and tone.docked_nucleus_slot_id in slot_id_map
                else None
            )
            cloned_tones.append(
                tone.model_copy(
                    update={
                        "tone_id": f"T_{cell_form_id}_stem_{t_idx}",
                        "docked_nucleus_slot_id": docked,
                    }
                )
            )

        all_slots: list[SegSlot]
        all_morphs: list[Morph]
        all_boundaries: list[BoundarySlot]
        all_tones: list[ToneAuto] = list(cloned_tones)

        if cell_spec.segments:
            affix_morph_id = f"M_{cell_form_id}_affix"
            affix_morph = Morph(
                morph_id=affix_morph_id,
                etymon_id=cell_spec.etymon_id,
                role=cell_spec.role,
                gloss=cell_spec.cell_id,
                is_borrowed=False,
            )
            affix_slots: list[SegSlot] = []
            affix_tone_idx = 0
            for a_idx, seg in enumerate(cell_spec.segments):
                a_sid = f"S_{cell_form_id}_affix_{a_idx}"
                affix_slots.append(
                    SegSlot(
                        slot_id=a_sid,
                        symbol=seg,
                        morph_id=affix_morph_id,
                        origin_etymon_id=cell_spec.etymon_id,
                        is_borrowed=False,
                    )
                )
                if get_feature_vector(seg)["syllabic"] == "+":
                    t_targets: tuple[ToneLevelVal, ...] | None = None
                    t_chao: str | None = None
                    t_cat: str | None = None
                    if eff_policy is AffixTonePolicy.TONELESS:
                        t_targets, t_chao, t_cat = None, None, None
                    elif eff_policy in (AffixTonePolicy.STEM_SPREAD, AffixTonePolicy.POLAR) and eff_tone_map:
                        t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                            affix_policy=eff_policy,
                            tone_realization_map=eff_tone_map,
                            tone_targets_map=tone_targets_map,
                            stem_form=stem_form,
                            affix_role=cell_spec.role,
                            checked_tone_categories=eff_checked,
                        )
                    elif cell_spec.surface_chao is not None and cell_spec.tone_targets is not None:
                        t_targets = cell_spec.tone_targets
                        t_chao = cell_spec.surface_chao
                        t_cat = cell_spec.tone_category
                    elif eff_policy is AffixTonePolicy.DEFAULT_LOW and eff_tone_map:
                        t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                            affix_policy=AffixTonePolicy.DEFAULT_LOW,
                            tone_realization_map=eff_tone_map,
                            tone_targets_map=tone_targets_map,
                            checked_tone_categories=eff_checked,
                        )
                    if t_chao is not None and t_targets is not None:
                        all_tones.append(
                            ToneAuto(
                                tone_id=f"T_{cell_form_id}_affix_{affix_tone_idx}",
                                targets=t_targets,
                                docked_nucleus_slot_id=a_sid,
                                surface_chao=t_chao,
                                tone_category=t_cat,
                            )
                        )
                        affix_tone_idx += 1

            if cell_spec.role is MorphRole.PREFIX:
                shift = len(affix_slots)
                shifted_boundaries = [
                    b.model_copy(update={"after_slot_index": b.after_slot_index + shift})
                    for b in cloned_boundaries
                ]
                all_slots = affix_slots + cloned_stem_slots
                all_morphs = [affix_morph] + cloned_morphs
                if cell_spec.early_fuse:
                    all_boundaries = shifted_boundaries
                else:
                    affix_boundary = BoundarySlot(
                        boundary_id=f"B_{cell_form_id}_affix",
                        symbol="-",
                        after_slot_index=shift - 1,
                        left_morph_id=affix_morph_id,
                        right_morph_id=cloned_stem_slots[0].morph_id,
                    )
                    all_boundaries = [affix_boundary] + shifted_boundaries
            else:
                all_slots = cloned_stem_slots + affix_slots
                all_morphs = cloned_morphs + [affix_morph]
                if cell_spec.early_fuse:
                    all_boundaries = cloned_boundaries
                else:
                    affix_boundary = BoundarySlot(
                        boundary_id=f"B_{cell_form_id}_affix",
                        symbol="-",
                        after_slot_index=len(cloned_stem_slots) - 1,
                        left_morph_id=cloned_stem_slots[-1].morph_id,
                        right_morph_id=affix_morph_id,
                    )
                    all_boundaries = cloned_boundaries + [affix_boundary]
        else:
            all_slots = cloned_stem_slots
            all_morphs = cloned_morphs
            all_boundaries = cloned_boundaries

        all_boundaries = [
            b.model_copy(
                update={
                    "left_morph_id": all_slots[b.after_slot_index].morph_id,
                    "right_morph_id": all_slots[b.after_slot_index + 1].morph_id,
                }
            )
            for b in sorted(all_boundaries, key=lambda item: item.after_slot_index)
            if 0 <= b.after_slot_index < len(all_slots) - 1
        ]

        cell_form = WordForm(
            form_id=cell_form_id,
            variety_id=target_variety,
            concept_id=target_concept,
            cell_id=cell_spec.cell_id,
            slots=tuple(all_slots),
            boundaries=tuple(all_boundaries),
            morphs=tuple(all_morphs),
            tones=tuple(all_tones),
            syllables=(),
            etymon_id=stem_form.etymon_id,
            is_loan=stem_form.is_loan,
            loan_event_id=stem_form.loan_event_id,
            has_noise=stem_form.has_noise,
        )
        if syllabify_fn is not None:
            cell_form = syllabify_fn(cell_form)

        cells.append(
            ParadigmCell(
                cell_id=cell_spec.cell_id,
                features=cell_spec.features,
                is_citation=cell_spec.is_citation,
                form=cell_form,
            )
        )

    paradigm_id = validate_safe_identifier(
        f"PAR_{sanitize_id_fragment(target_variety)}_{sanitize_id_fragment(target_concept)}",
        field_name="paradigm_id",
    )
    return InflectionalParadigm(
        paradigm_id=paradigm_id,
        variety_id=target_variety,
        concept_id=target_concept,
        pos=template.pos,
        class_id=template.class_id,
        stem_etymon_id=stem_form.etymon_id,
        citation_cell_id=template.citation_cell_id,
        cells=tuple(cells),
    )


def _compute_stability_affinities(
    cids: Sequence[str],
    concept_profiles: Mapping[str, ConceptProfile],
) -> dict[str, float]:
    """Map each concept to a normalized stability affinity ``s in [0, 1]``.

    ``s = 1.0`` corresponds to the lowest ``stability_gamma`` (ultra-stable core);
    ``s = 0.0`` corresponds to the highest ``stability_gamma`` (least stable).
    Equal ``stability_gamma`` values receive identical mid-rank affinities.
    """
    n = len(cids)
    if n <= 1:
        return {cid: 0.5 for cid in cids}

    ordered = sorted(
        cids,
        key=lambda cid: (
            float(concept_profiles[cid].stability_gamma) if cid in concept_profiles else 1.0,
            cid,
        ),
    )
    gammas = [
        float(concept_profiles[cid].stability_gamma) if cid in concept_profiles else 1.0
        for cid in ordered
    ]

    affinities: dict[str, float] = {}
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(gammas[j] - gammas[i]) <= 1e-12:
            j += 1
        mid_rank = 0.5 * (i + (j - 1))
        # rank 0 (lowest gamma = most stable) -> s = 1.0; rank n-1 -> s = 0.0
        s_val = 1.0 - (mid_rank / float(n - 1))
        for k in range(i, j):
            affinities[ordered[k]] = s_val
        i = j
    return affinities


def _assign_inflectional_classes(
    entries: Mapping[str, LexemeEntry],
    templates: ParadigmTemplateSet,
    concept_profiles: Mapping[str, ConceptProfile],
    rng: np.random.Generator,
) -> dict[str, ParadigmTemplate]:
    """Assign each lexeme to an inflectional-class ``ParadigmTemplate``.

    For multi-class POS (``NOUN``/``VERB`` with 2 or 3 classes), targets:
    - 2 classes: ~68% ``cls_major``, ~32% ``cls_minor``
    - 3 classes: ~62% ``cls_major``, ~26% ``cls_minor``, ~12% ``cls_archaic``
    while biasing low-``stability_gamma`` (ultra-stable core) items strongly toward
    ``cls_archaic`` and ``cls_minor`` (mirroring Germanic strong verbs / Romance irregulars).
    """
    by_pos: dict[PartOfSpeech, list[str]] = {}
    for cid in sorted(entries):
        by_pos.setdefault(entries[cid].pos, []).append(cid)

    chosen: dict[str, ParadigmTemplate] = {}
    for pos, cids in by_pos.items():
        classes = templates.classes_for_pos(pos)
        if len(classes) <= 1:
            primary = classes[0]
            for cid in cids:
                chosen[cid] = primary
            continue

        affinities = _compute_stability_affinities(cids, concept_profiles)
        n_cls = len(classes)
        assigned_idx: dict[str, int] = {}

        for cid in cids:
            s_i = affinities[cid]
            u = float(rng.random())
            if n_cls == 2:
                # Exact mean over s in [0, 1]: E[p_minor] = 0.32 * (0.40 + 0.60) = 0.32
                p_minor = 0.32 * (0.40 + 1.20 * s_i)
                assigned_idx[cid] = 1 if u < p_minor else 0
            else:
                # 3 classes: exact means over s in [0, 1]:
                # E[p_archaic] = 0.12 * (0.20 + 2.40 / 3) = 0.12
                # E[p_minor]   = 0.26 * (0.45 + 1.10 / 2) = 0.26
                # E[p_major]   = 0.62
                p_archaic = 0.12 * (0.20 + 2.40 * (s_i * s_i))
                p_minor = 0.26 * (0.45 + 1.10 * s_i)
                if u < p_archaic:
                    assigned_idx[cid] = 2
                elif u < p_archaic + p_minor:
                    assigned_idx[cid] = 1
                else:
                    assigned_idx[cid] = 0

        # Small-N safeguard: ensure every configured class is populated when len(cids) >= n_cls,
        # placing missing archaic/minor classes on the most stable concepts.
        if len(cids) >= n_cls:
            stable_order = sorted(
                cids,
                key=lambda cid: (
                    float(concept_profiles[cid].stability_gamma) if cid in concept_profiles else 1.0,
                    cid,
                ),
            )
            present = set(assigned_idx.values())
            if n_cls >= 3 and 2 not in present:
                assigned_idx[stable_order[0]] = 2
                present = set(assigned_idx.values())
            if n_cls >= 2 and 1 not in present:
                pick = next((c for c in stable_order if assigned_idx[c] != 2), stable_order[0])
                assigned_idx[pick] = 1
                present = set(assigned_idx.values())
            if 0 not in present:
                # Pick the least stable concept whose class has > 1 member (or least stable overall).
                counts = Counter(assigned_idx.values())
                pick_maj = next(
                    (c for c in reversed(stable_order) if counts[assigned_idx[c]] > 1),
                    stable_order[-1],
                )
                assigned_idx[pick_maj] = 0

        for cid in cids:
            chosen[cid] = classes[assigned_idx[cid]]

    return chosen


def initialize_paradigms(
    proto_lexicon: InitializedProtoLexicon,
    morphology_config: MorphologyConfig,
    consonants: Sequence[str],
    vowels: Sequence[str],
    rng: np.random.Generator,
    *,
    priors: BundledPriors | None = None,
    affix_tone_policy: AffixTonePolicy | None = None,
    inventory: Any | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[dict[str, LexemeEntry], dict[str, LexemeEntry], ParadigmTemplateSet]:
    """Build paradigm templates and inflect every core and latent-pool root lexeme."""
    if affix_tone_policy is not None:
        eff_policy = affix_tone_policy
    elif inventory is not None:
        eff_policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
    else:
        eff_policy = getattr(proto_lexicon, "affix_tone_policy", AffixTonePolicy.TONELESS)

    eff_tone_map = proto_lexicon.tone_realization_map or None
    eff_targets_map = proto_lexicon.tone_targets_map or None
    eff_checked = (
        tuple(getattr(inventory, "checked_tone_categories", ()) or ())
        if inventory is not None
        else tuple(getattr(proto_lexicon, "checked_tone_categories", ()) or ())
    )

    templates = build_paradigm_templates(
        morphology_config,
        consonants,
        vowels,
        rng,
        priors=priors,
        tone_realization_map=eff_tone_map,
        tone_targets_map=eff_targets_map,
        affix_tone_policy=eff_policy,
        inventory=inventory,
    )
    concept_profiles = proto_lexicon.concept_profiles_by_id()

    def _inflect_map(entries: Mapping[str, LexemeEntry]) -> dict[str, LexemeEntry]:
        class_map = _assign_inflectional_classes(entries, templates, concept_profiles, rng)
        updated: dict[str, LexemeEntry] = {}
        for cid, entry in entries.items():
            stem_form = entry.citation_forms[0]
            tmpl = class_map.get(cid, templates.for_pos(entry.pos))
            paradigm = inflect_stem(
                stem_form,
                tmpl,
                variety_id=proto_lexicon.variety_id,
                concept_id=cid,
                available_vowels=vowels,
                affix_tone_policy=eff_policy,
                tone_realization_map=eff_tone_map,
                tone_targets_map=eff_targets_map,
                checked_tone_categories=eff_checked,
                syllabify_fn=syllabify_fn,
            )
            citation_cell = next(c for c in paradigm.cells if c.cell_id == paradigm.citation_cell_id)
            updated[cid] = entry.model_copy(
                update={
                    "citation_forms": (citation_cell.form,),
                    "paradigm": paradigm,
                }
            )
        return updated

    new_core = _inflect_map(proto_lexicon.core_lexicon)
    new_pool = _inflect_map(proto_lexicon.latent_pool)
    return new_core, new_pool, templates


# ---------------------------------------------------------------------------
# Kuryłowicz / Mańczak Analogical Leveling
# ---------------------------------------------------------------------------


def leveling_resistance_multiplier(stability_gamma: float) -> float:
    """Return leveling susceptibility in ``(0, 1]`` decreasing for high-stability relics.

    High-stability / high-frequency core items (``stability_gamma <= 0.65``) strongly
    resist analogical leveling (multiplier ``<= 0.15``), preserving authentic
    irregular allomorphy relics on bundled priors (where ``min(gamma) ~= 0.44``);
    low-stability items level readily.
    """
    gamma = max(0.01, float(stability_gamma))
    if gamma <= 0.65:
        return 0.04 + 0.11 * (gamma / 0.65)
    return min(1.0, 0.15 + 0.85 * (((gamma - 0.65) / 0.55) ** 1.2))


def _extract_morph_span(
    form: WordForm,
    target_morph_id: str,
) -> tuple[int, int, tuple[SegSlot, ...]] | None:
    """Return contiguous ``(start_idx, end_idx_exclusive, slots)`` for ``target_morph_id``."""
    indices = [idx for idx, s in enumerate(form.slots) if s.morph_id == target_morph_id]
    if not indices:
        return None
    start, end = indices[0], indices[-1] + 1
    if end - start != len(indices):
        return None
    return start, end, tuple(form.slots[start:end])


def _find_root_morph_id(form: WordForm, stem_etymon_id: str | None = None) -> str | None:
    """Locate the primary ``MorphRole.ROOT`` morph ID in ``form``."""
    if stem_etymon_id is not None:
        for m in form.morphs:
            if m.role is MorphRole.ROOT and m.etymon_id == stem_etymon_id:
                return m.morph_id
    for m in form.morphs:
        if m.role is MorphRole.ROOT:
            return m.morph_id
    return form.morphs[0].morph_id if form.morphs else None


def _replace_morph_slots_by_analogy(
    target_form: WordForm,
    target_morph_id: str,
    model_slots: Sequence[SegSlot],
    *,
    new_form_id: str,
    model_form: WordForm | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> tuple[WordForm, tuple[str, ...], tuple[str, ...]] | None:
    """Replace ``target_morph_id``'s slots in ``target_form`` with cloned ``model_slots``."""
    span = _extract_morph_span(target_form, target_morph_id)
    if span is None or not model_slots:
        return None
    start, end, old_span_slots = span
    old_symbols = tuple(s.symbol for s in old_span_slots)
    model_symbols = tuple(s.symbol for s in model_slots)
    if old_symbols == model_symbols:
        return None

    old_slot_ids = tuple(s.slot_id for s in old_span_slots)
    delta_len = len(model_slots) - len(old_span_slots)
    safe_fid = sanitize_id_fragment(new_form_id)

    new_span_slots: list[SegSlot] = []
    for idx, m_slot in enumerate(model_slots):
        new_span_slots.append(
            SegSlot(
                slot_id=f"S_{safe_fid}_lvl_{idx}",
                symbol=m_slot.symbol,
                morph_id=target_morph_id,
                origin_etymon_id=old_span_slots[0].origin_etymon_id or m_slot.origin_etymon_id,
                is_borrowed=old_span_slots[0].is_borrowed,
                features=m_slot.features,
            )
        )
    new_slot_ids = tuple(s.slot_id for s in new_span_slots)

    rebuilt_slots = (
        list(target_form.slots[:start])
        + new_span_slots
        + list(target_form.slots[end:])
    )
    surviving_slot_ids = {s.slot_id for s in rebuilt_slots}

    # Shift boundaries strictly after the replaced span; keep boundaries at start-1 and end-1 valid
    # with left_morph_id / right_morph_id synchronized to adjacent slots.
    rebuilt_boundaries: list[BoundarySlot] = []
    seen_boundary_pos: set[int] = set()
    for b in sorted(target_form.boundaries, key=lambda item: item.after_slot_index):
        if b.after_slot_index < start:
            new_after = b.after_slot_index
        elif b.after_slot_index >= end - 1:
            new_after = b.after_slot_index + delta_len
        else:
            # Boundary internal to the replaced morph span is dropped.
            continue
        if 0 <= new_after < len(rebuilt_slots) - 1 and new_after not in seen_boundary_pos:
            seen_boundary_pos.add(new_after)
            rebuilt_boundaries.append(
                b.model_copy(
                    update={
                        "after_slot_index": new_after,
                        "left_morph_id": rebuilt_slots[new_after].morph_id,
                        "right_morph_id": rebuilt_slots[new_after + 1].morph_id,
                    }
                )
            )

    # Deduplicate and remap tones strictly 1-to-1 per vowel nucleus slot.
    old_span_pos = {sid: idx for idx, sid in enumerate(old_slot_ids)}
    old_span_tone_by_pos: dict[int, ToneAuto] = {}
    other_tones: list[ToneAuto] = []
    used_tone_ids: set[str] = set()
    docked_seen: set[str] = set()

    for tone in target_form.tones:
        docked = tone.docked_nucleus_slot_id
        if docked is not None and docked in old_span_pos:
            pos = old_span_pos[docked]
            if pos not in old_span_tone_by_pos:
                old_span_tone_by_pos[pos] = tone
        elif docked is None:
            if tone.tone_id not in used_tone_ids:
                used_tone_ids.add(tone.tone_id)
                other_tones.append(tone)
        elif docked in surviving_slot_ids and docked not in docked_seen:
            docked_seen.add(docked)
            used_tone_ids.add(tone.tone_id)
            other_tones.append(tone)

    old_span_tones = [old_span_tone_by_pos[pos] for pos in sorted(old_span_tone_by_pos)]

    model_tone_by_slot: dict[str, ToneAuto] = {}
    if model_form is not None:
        for tone in model_form.tones:
            if (
                tone.docked_nucleus_slot_id is not None
                and tone.docked_nucleus_slot_id not in model_tone_by_slot
            ):
                model_tone_by_slot[tone.docked_nucleus_slot_id] = tone

    new_span_vowels = [
        (new_slot.slot_id, m_slot.slot_id)
        for new_slot, m_slot in zip(new_span_slots, model_slots, strict=True)
        if get_feature_vector(new_slot.symbol)["syllabic"] == "+"
    ]
    span_rebuilt_tones: list[ToneAuto] = []
    for v_idx, (new_sid, model_sid) in enumerate(new_span_vowels):
        if new_sid in docked_seen:
            continue
        src_tone: ToneAuto | None = None
        if model_sid in model_tone_by_slot:
            src_tone = model_tone_by_slot[model_sid]
        elif v_idx < len(old_span_tones):
            src_tone = old_span_tones[v_idx]
        elif old_span_tones:
            src_tone = old_span_tones[-1]
        if src_tone is None:
            continue
        tid = f"T_{safe_fid}_lvl_{v_idx}"
        while tid in used_tone_ids:
            tid = f"{tid}_x"
        used_tone_ids.add(tid)
        docked_seen.add(new_sid)
        span_rebuilt_tones.append(
            src_tone.model_copy(
                update={
                    "tone_id": tid,
                    "docked_nucleus_slot_id": new_sid,
                }
            )
        )

    slot_order = {s.slot_id: idx for idx, s in enumerate(rebuilt_slots)}
    rebuilt_tones = sorted(
        other_tones + span_rebuilt_tones,
        key=lambda t: (
            slot_order.get(t.docked_nucleus_slot_id, len(rebuilt_slots))
            if t.docked_nucleus_slot_id is not None
            else len(rebuilt_slots) + 1
        ),
    )

    rebuilt = WordForm(
        form_id=validate_safe_identifier(new_form_id, field_name="form_id"),
        variety_id=target_form.variety_id,
        concept_id=target_form.concept_id,
        cell_id=target_form.cell_id,
        slots=tuple(rebuilt_slots),
        boundaries=tuple(rebuilt_boundaries),
        morphs=target_form.morphs,
        tones=tuple(rebuilt_tones),
        syllables=(),
        etymon_id=target_form.etymon_id,
        is_loan=target_form.is_loan,
        loan_event_id=target_form.loan_event_id,
        has_noise=target_form.has_noise or (model_form is not None and model_form.has_noise),
    )
    if syllabify_fn is not None:
        rebuilt = syllabify_fn(rebuilt)
    else:
        rebuilt = syllabify_word(rebuilt)
    return rebuilt, old_slot_ids, new_slot_ids


def _extract_stem_form_from_paradigm(
    paradigm: InflectionalParadigm,
    old_template: ParadigmTemplate | None = None,
) -> WordForm | None:
    """Extract the current uninflected stem ``WordForm`` from a paradigm's citation cell.

    Preserves root/compound/derivational morphs, internal boundaries, stem tones,
    and provenance metadata (``etymon_id``, ``is_loan``, ``loan_event_id``, ``has_noise``)
    while stripping only the paradigm's inflectional affix morph(s).
    """
    cit_cell = next(
        (c for c in paradigm.cells if c.cell_id == paradigm.citation_cell_id),
        paradigm.cells[0],
    )
    cit_form = cit_cell.form
    inflectional_etymons = (
        {cs.etymon_id for cs in old_template.cells} if old_template is not None else set()
    )
    strip_morph_ids = {
        m.morph_id
        for m in cit_form.morphs
        if m.role in (MorphRole.PREFIX, MorphRole.SUFFIX)
        and (
            m.etymon_id in inflectional_etymons
            or m.etymon_id.startswith("ETY_AFFIX_")
            or m.gloss == cit_cell.cell_id
        )
    }
    kept_morphs = [m for m in cit_form.morphs if m.morph_id not in strip_morph_ids]
    if not kept_morphs:
        kept_morphs = [
            m for m in cit_form.morphs if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)
        ] or [cit_form.morphs[0]]

    kept_mid_set = {m.morph_id for m in kept_morphs}
    kept_indexed_slots = [
        (idx, slot) for idx, slot in enumerate(cit_form.slots) if slot.morph_id in kept_mid_set
    ]
    if not kept_indexed_slots:
        return None

    stem_slots = tuple(slot for _, slot in kept_indexed_slots)
    active_mids = {s.morph_id for s in stem_slots}
    stem_morphs = tuple(m for m in kept_morphs if m.morph_id in active_mids)
    if not stem_morphs:
        return None

    old_idx_to_new = {
        orig_idx: new_idx for new_idx, (orig_idx, _) in enumerate(kept_indexed_slots)
    }
    stem_boundaries: list[BoundarySlot] = []
    seen_bpos: set[int] = set()
    for b in sorted(cit_form.boundaries, key=lambda item: item.after_slot_index):
        left_new = old_idx_to_new.get(b.after_slot_index)
        right_new = old_idx_to_new.get(b.after_slot_index + 1)
        if (
            left_new is not None
            and right_new is not None
            and right_new == left_new + 1
            and left_new not in seen_bpos
        ):
            seen_bpos.add(left_new)
            stem_boundaries.append(
                b.model_copy(
                    update={
                        "after_slot_index": left_new,
                        "left_morph_id": stem_slots[left_new].morph_id,
                        "right_morph_id": stem_slots[right_new].morph_id,
                    }
                )
            )

    stem_slot_ids = {s.slot_id for s in stem_slots}
    stem_tones = tuple(
        t
        for t in cit_form.tones
        if t.docked_nucleus_slot_id is None or t.docked_nucleus_slot_id in stem_slot_ids
    )
    stem_form_id = validate_safe_identifier(
        f"{sanitize_id_fragment(cit_form.form_id)}_stem",
        field_name="form_id",
    )
    return WordForm(
        form_id=stem_form_id,
        variety_id=cit_form.variety_id,
        concept_id=cit_form.concept_id,
        cell_id="citation",
        slots=stem_slots,
        boundaries=tuple(stem_boundaries),
        morphs=stem_morphs,
        tones=stem_tones,
        syllables=(),
        etymon_id=cit_form.etymon_id,
        is_loan=cit_form.is_loan,
        loan_event_id=cit_form.loan_event_id,
        has_noise=cit_form.has_noise,
    )


def apply_analogical_leveling(
    lexemes: Mapping[str, LexemeEntry],
    concept_profiles: Mapping[str, ConceptProfile],
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    leveling_rate_per_ky: float = 0.40,
    dt_effective_ky: float = 1.0,
    leveling_probability: float | None = None,
    strategy: Literal["citation", "majority", "auto"] = "auto",
    include_compound_leveling: bool = True,
    templates: ParadigmTemplateSet | None = None,
    class_migration_rate_per_ky: float = 0.0,
    class_contagion_strength: float = 1.5,
    available_vowels: Sequence[str] = ("a", "i", "u"),
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    syllabify_fn: SyllabifyFn | None = None,
    concept_rng_factory: Callable[[str, str], np.random.Generator] | None = None,
) -> ParadigmEvolutionResult:
    """Apply Kuryłowicz / Mańczak analogical leveling and inter-class productive migration.

    - **Operator A (Class-Contagion Intra-Paradigm Stem Leveling)**: groups multi-cell
      paradigms by ``(pos, class_id)``, processes concepts from highest ``stability_gamma``
      (least stable / lowest frequency) to lowest ``stability_gamma`` (most stable core),
      and boosts leveling probability within each class as peers level. Also performs
      simplex -> compound leveling when ``include_compound_leveling=True``.
    - **Operator B (Inter-Class Productive Migration)**: when ``templates`` is provided
      and ``class_migration_rate_per_ky > 0``, non-major-class entries can migrate into
      the productive ``cls_major`` template (with stability resistance and intra-class
      contagion), re-inflecting their current stem and emitting ``EdgeTag.ANALOGY``.
    """
    base_prob = (
        float(leveling_probability)
        if leveling_probability is not None
        else (1.0 - math.exp(-max(0.0, float(leveling_rate_per_ky)) * max(0.0, float(dt_effective_ky))))
    )
    base_mig_prob = (
        1.0 - math.exp(-max(0.0, float(class_migration_rate_per_ky)) * max(0.0, float(dt_effective_ky)))
        if (templates is not None and float(class_migration_rate_per_ky) > 0.0)
        else 0.0
    )
    if base_prob <= 0.0 and base_mig_prob <= 0.0:
        return ParadigmEvolutionResult(lexemes=dict(lexemes))

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_ANALOGY_{safe_branch}_{step_order}"

    updated: dict[str, LexemeEntry] = dict(lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_concept_set: set[str] = set()
    affected_form_ids: list[str] = []
    edge_counter = 0
    contagion_boosted_count = 0
    leveled_classes: set[str] = set()
    class_migrations_count = 0
    intra_leveled_cids: set[str] = set()
    eff_contagion = max(0.0, float(class_contagion_strength))

    def _record_affected_concept(cid_val: str) -> None:
        if cid_val not in affected_concept_set:
            affected_concept_set.add(cid_val)
            affected_concepts.append(cid_val)

    def _rng_for(op_tag: str, cid_val: str) -> np.random.Generator:
        if concept_rng_factory is not None:
            return concept_rng_factory(op_tag, cid_val)
        return rng

    # Index simplex citation root stems by etymon_id for simplex -> compound leveling.
    simplex_stem_by_etymon: dict[str, tuple[str, tuple[SegSlot, ...], WordForm]] = {}
    for entry in lexemes.values():
        cit_form = entry.citation_forms[0]
        if len([m for m in cit_form.morphs if m.role in (MorphRole.ROOT, MorphRole.COMPOUND_STEM)]) == 1:
            root_mid = _find_root_morph_id(cit_form, cit_form.etymon_id)
            if root_mid is not None:
                span = _extract_morph_span(cit_form, root_mid)
                if span is not None:
                    simplex_stem_by_etymon[cit_form.etymon_id] = (cit_form.form_id, span[2], cit_form)

    # ------------------------------------------------------------------
    # Operator A1: Class-Contagion Intra-Paradigm Stem Leveling
    # ------------------------------------------------------------------
    if base_prob > 0.0:
        class_groups: dict[tuple[PartOfSpeech, str], list[str]] = {}
        for cid in sorted(lexemes):
            entry = lexemes[cid]
            if entry.paradigm is not None and len(entry.paradigm.cells) >= 2:
                class_groups.setdefault((entry.pos, entry.paradigm.class_id), []).append(cid)

        for pos, cls_id in sorted(class_groups, key=lambda key: (key[0].value, key[1])):
            group_cids = sorted(
                class_groups[(pos, cls_id)],
                key=lambda c: (
                    -(float(concept_profiles[c].stability_gamma) if c in concept_profiles else 1.0),
                    c,
                ),
            )
            cls_total = len(group_cids)
            leveled_in_cls = 0

            for cid in group_cids:
                entry = updated[cid]
                paradigm = entry.paradigm
                if paradigm is None or len(paradigm.cells) < 2:
                    continue
                prof = concept_profiles.get(cid)
                gamma = prof.stability_gamma if prof is not None else 1.0
                eff_prob = min(1.0, base_prob * leveling_resistance_multiplier(gamma))
                p_cap = max(0.95, eff_prob)
                p_eff = min(
                    p_cap,
                    eff_prob * (1.0 + eff_contagion * (leveled_in_cls / float(max(1, cls_total)))),
                )
                contagion_boosted = leveled_in_cls > 0 and eff_contagion > 0.0 and p_eff > eff_prob

                cell_stems: dict[str, tuple[str, tuple[SegSlot, ...]]] = {}
                for cell in paradigm.cells:
                    rmid = _find_root_morph_id(cell.form, paradigm.stem_etymon_id)
                    if rmid is None:
                        continue
                    span = _extract_morph_span(cell.form, rmid)
                    if span is not None:
                        cell_stems[cell.cell_id] = (rmid, span[2])

                distinct_stems = {
                    tuple(s.symbol for s in slots) for _, slots in cell_stems.values()
                }
                lvl_rng = _rng_for("lvl", cid)
                if len(distinct_stems) > 1 and float(lvl_rng.random()) < p_eff:
                    chosen_strategy = strategy
                    if chosen_strategy == "auto":
                        chosen_strategy = "citation" if float(lvl_rng.random()) < 0.70 else "majority"

                    if chosen_strategy == "citation" and paradigm.citation_cell_id in cell_stems:
                        model_cell_id = paradigm.citation_cell_id
                        model_slots = cell_stems[model_cell_id][1]
                    else:
                        counts = Counter(
                            tuple(s.symbol for s in slots) for _, slots in cell_stems.values()
                        )
                        cit_syms = (
                            tuple(s.symbol for s in cell_stems[paradigm.citation_cell_id][1])
                            if paradigm.citation_cell_id in cell_stems
                            else None
                        )
                        # Break ties toward citation_cell_id (Kuryłowicz unmarked base).
                        best_syms = max(
                            counts.keys(),
                            key=lambda syms: (counts[syms], 1 if syms == cit_syms else 0),
                        )
                        model_cell_id = next(
                            cid_k
                            for cid_k, (_, sls) in cell_stems.items()
                            if tuple(s.symbol for s in sls) == best_syms
                        )
                        model_slots = cell_stems[model_cell_id][1]

                    model_form = next(c.form for c in paradigm.cells if c.cell_id == model_cell_id)
                    new_cells: list[ParadigmCell] = []
                    leveled_any = False
                    note_suffix = ":contagion" if contagion_boosted else ""
                    for cell in paradigm.cells:
                        if cell.cell_id == model_cell_id or cell.cell_id not in cell_stems:
                            new_cells.append(cell)
                            continue
                        rmid = cell_stems[cell.cell_id][0]
                        new_fid = (
                            f"F_{sanitize_id_fragment(cell.form.variety_id)}_{sanitize_id_fragment(cid)}_"
                            f"{sanitize_id_fragment(cell.cell_id)}_lvl{step_order}"
                        )
                        replaced = _replace_morph_slots_by_analogy(
                            cell.form,
                            rmid,
                            model_slots,
                            new_form_id=new_fid,
                            model_form=model_form,
                            syllabify_fn=syllabify_fn,
                        )
                        if replaced is None:
                            new_cells.append(cell)
                            continue
                        new_form, old_sids, new_sids = replaced
                        leveled_any = True
                        new_cells.append(cell.model_copy(update={"form": new_form}))
                        affected_form_ids.append(new_form.form_id)
                        edges.append(
                            DerivationEdge(
                                edge_id=f"E_{safe_branch}_{step_order}_ANALOGY_{edge_counter}",
                                branch_id=branch_id,
                                event_id=event_id,
                                tag=EdgeTag.ANALOGY,
                                source_form_id=cell.form.form_id,
                                target_form_id=new_form.form_id,
                                source_slot_ids=old_sids,
                                target_slot_ids=new_sids,
                                note=f"paradigm_leveling:{chosen_strategy}:from_{model_cell_id}{note_suffix}",
                            )
                        )
                        edge_counter += 1

                    if leveled_any:
                        new_paradigm = paradigm.model_copy(update={"cells": tuple(new_cells)})
                        cit_cell = next(
                            c for c in new_paradigm.cells if c.cell_id == new_paradigm.citation_cell_id
                        )
                        new_cit_forms = (cit_cell.form,) + entry.citation_forms[1:]
                        updated[cid] = entry.model_copy(
                            update={
                                "paradigm": new_paradigm,
                                "citation_forms": new_cit_forms,
                            }
                        )
                        _record_affected_concept(cid)
                        intra_leveled_cids.add(cid)
                        leveled_in_cls += 1
                        leveled_classes.add(f"{pos.value}:{cls_id}")
                        if contagion_boosted:
                            contagion_boosted_count += 1

        # ------------------------------------------------------------------
        # Operator A2: Simplex -> Compound analogical leveling across shared etymon_id
        # ------------------------------------------------------------------
        if include_compound_leveling:
            for cid in sorted(lexemes):
                if cid in intra_leveled_cids:
                    continue
                entry = updated[cid]
                prof = concept_profiles.get(cid)
                gamma = prof.stability_gamma if prof is not None else 1.0
                eff_prob = min(1.0, base_prob * leveling_resistance_multiplier(gamma))

                cit_form = entry.citation_forms[0]
                all_stem_morphs = [
                    m for m in cit_form.morphs if m.role in (MorphRole.COMPOUND_STEM, MorphRole.ROOT)
                ]
                if len(all_stem_morphs) >= 2:
                    cmpd_rng = _rng_for("cmpd", cid)
                    for cm_ord, cm in enumerate(all_stem_morphs):
                        if cm.etymon_id not in simplex_stem_by_etymon:
                            continue
                        simplex_fid, simplex_slots, simplex_form = simplex_stem_by_etymon[cm.etymon_id]
                        if simplex_fid == cit_form.form_id:
                            continue
                        span = _extract_morph_span(cit_form, cm.morph_id)
                        if span is None:
                            continue
                        cur_syms = tuple(s.symbol for s in span[2])
                        model_syms = tuple(s.symbol for s in simplex_slots)
                        if cur_syms != model_syms and float(cmpd_rng.random()) < eff_prob:
                            if entry.paradigm is not None:
                                new_cells_cmpd: list[ParadigmCell] = []
                                leveled_cmpd = False
                                for cell in entry.paradigm.cells:
                                    cell_stem_morphs = [
                                        m
                                        for m in cell.form.morphs
                                        if m.role in (MorphRole.COMPOUND_STEM, MorphRole.ROOT)
                                    ]
                                    target_m: Morph | None = None
                                    if (
                                        cm_ord < len(cell_stem_morphs)
                                        and cell_stem_morphs[cm_ord].etymon_id == cm.etymon_id
                                    ):
                                        target_m = cell_stem_morphs[cm_ord]
                                    else:
                                        target_m = next(
                                            (
                                                m
                                                for m in cell_stem_morphs
                                                if m.etymon_id == cm.etymon_id and m.role is cm.role
                                            ),
                                            None,
                                        ) or next(
                                            (m for m in cell_stem_morphs if m.etymon_id == cm.etymon_id),
                                            None,
                                        )
                                    if target_m is None:
                                        new_cells_cmpd.append(cell)
                                        continue
                                    cell_new_fid = (
                                        f"F_{sanitize_id_fragment(cell.form.variety_id)}_{sanitize_id_fragment(cid)}_"
                                        f"{sanitize_id_fragment(cell.cell_id)}_cmpdlvl{step_order}"
                                    )
                                    replaced = _replace_morph_slots_by_analogy(
                                        cell.form,
                                        target_m.morph_id,
                                        simplex_slots,
                                        new_form_id=cell_new_fid,
                                        model_form=simplex_form,
                                        syllabify_fn=syllabify_fn,
                                    )
                                    if replaced is None:
                                        new_cells_cmpd.append(cell)
                                        continue
                                    new_cell_form, old_sids, new_sids = replaced
                                    leveled_cmpd = True
                                    new_cells_cmpd.append(cell.model_copy(update={"form": new_cell_form}))
                                    affected_form_ids.append(new_cell_form.form_id)
                                    edges.append(
                                        DerivationEdge(
                                            edge_id=f"E_{safe_branch}_{step_order}_ANALOGY_{edge_counter}",
                                            branch_id=branch_id,
                                            event_id=event_id,
                                            tag=EdgeTag.ANALOGY,
                                            source_form_id=cell.form.form_id,
                                            target_form_id=new_cell_form.form_id,
                                            source_slot_ids=old_sids,
                                            target_slot_ids=new_sids,
                                            note=f"compound_leveling_from_simplex:{simplex_fid}",
                                        )
                                    )
                                    edge_counter += 1

                                if leveled_cmpd:
                                    new_paradigm = entry.paradigm.model_copy(
                                        update={"cells": tuple(new_cells_cmpd)}
                                    )
                                    cit_cell = next(
                                        c
                                        for c in new_paradigm.cells
                                        if c.cell_id == new_paradigm.citation_cell_id
                                    )
                                    updated[cid] = entry.model_copy(
                                        update={
                                            "citation_forms": (cit_cell.form,) + entry.citation_forms[1:],
                                            "paradigm": new_paradigm,
                                        }
                                    )
                                    _record_affected_concept(cid)
                                    break
                            else:
                                new_fid = f"F_{sanitize_id_fragment(cit_form.variety_id)}_{sanitize_id_fragment(cid)}_cmpdlvl{step_order}"
                                replaced = _replace_morph_slots_by_analogy(
                                    cit_form,
                                    cm.morph_id,
                                    simplex_slots,
                                    new_form_id=new_fid,
                                    model_form=simplex_form,
                                    syllabify_fn=syllabify_fn,
                                )
                                if replaced is not None:
                                    new_form, old_sids, new_sids = replaced
                                    updated[cid] = entry.model_copy(
                                        update={
                                            "citation_forms": (new_form,) + entry.citation_forms[1:],
                                            "paradigm": None,
                                        }
                                    )
                                    _record_affected_concept(cid)
                                    affected_form_ids.append(new_form.form_id)
                                    edges.append(
                                        DerivationEdge(
                                            edge_id=f"E_{safe_branch}_{step_order}_ANALOGY_{edge_counter}",
                                            branch_id=branch_id,
                                            event_id=event_id,
                                            tag=EdgeTag.ANALOGY,
                                            source_form_id=cit_form.form_id,
                                            target_form_id=new_form.form_id,
                                            source_slot_ids=old_sids,
                                            target_slot_ids=new_sids,
                                            note=f"compound_leveling_from_simplex:{simplex_fid}",
                                        )
                                    )
                                    edge_counter += 1
                                    break

    # ------------------------------------------------------------------
    # Operator B: Inter-Class Productive Migration (minor/archaic -> cls_major)
    # ------------------------------------------------------------------
    if templates is not None and base_mig_prob > 0.0:
        minor_groups: dict[tuple[PartOfSpeech, str], list[str]] = {}
        for cid in sorted(updated):
            entry = updated[cid]
            if entry.paradigm is None or entry.pos not in templates.templates:
                continue
            major_tpl = templates.for_pos(entry.pos)
            if entry.paradigm.class_id != major_tpl.class_id:
                minor_groups.setdefault((entry.pos, entry.paradigm.class_id), []).append(cid)

        mig_syllabify = syllabify_fn if syllabify_fn is not None else syllabify_word

        for pos, old_cls in sorted(minor_groups, key=lambda key: (key[0].value, key[1])):
            major_tpl = templates.for_pos(pos)
            old_tpl = templates.for_pos_and_class(pos, old_cls)
            group_cids = sorted(
                minor_groups[(pos, old_cls)],
                key=lambda c: (
                    -(float(concept_profiles[c].stability_gamma) if c in concept_profiles else 1.0),
                    c,
                ),
            )
            minor_cls_total = len(group_cids)
            migrated_in_cls = 0

            for cid in group_cids:
                entry = updated[cid]
                paradigm = entry.paradigm
                if paradigm is None or paradigm.class_id == major_tpl.class_id:
                    continue
                prof = concept_profiles.get(cid)
                gamma = prof.stability_gamma if prof is not None else 1.0
                p_mig = min(
                    0.90,
                    base_mig_prob
                    * leveling_resistance_multiplier(gamma)
                    * (1.0 + 0.5 * eff_contagion * (migrated_in_cls / float(max(1, minor_cls_total)))),
                )
                mig_rng = _rng_for("mig", cid)
                if float(mig_rng.random()) >= p_mig:
                    continue

                stem_form = _extract_stem_form_from_paradigm(paradigm, old_tpl)
                if stem_form is None:
                    continue

                mig_prefix = (
                    f"F_{sanitize_id_fragment(stem_form.variety_id)}_"
                    f"{sanitize_id_fragment(cid)}_mig{step_order}"
                )
                raw_migrated = inflect_stem(
                    stem_form,
                    major_tpl,
                    variety_id=stem_form.variety_id,
                    concept_id=cid,
                    form_id_prefix=mig_prefix,
                    available_vowels=available_vowels,
                    affix_tone_policy=templates.affix_tone_policy,
                    tone_realization_map=tone_realization_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=checked_tone_categories,
                    syllabify_fn=mig_syllabify,
                )

                # Preserve existing citation_cell_id if present in major_tpl.
                target_cit_cell_id = (
                    paradigm.citation_cell_id
                    if any(c.cell_id == paradigm.citation_cell_id for c in raw_migrated.cells)
                    else raw_migrated.citation_cell_id
                )

                old_cells_by_id = {c.cell_id: c for c in paradigm.cells}
                old_cit_form = old_cells_by_id[paradigm.citation_cell_id].form
                final_cells: list[ParadigmCell] = []
                mig_note = f"class_migration:{old_cls}->{major_tpl.class_id}"
                emitted_mig_edges = 0

                for new_cell in raw_migrated.cells:
                    is_cit_flag = new_cell.cell_id == target_cit_cell_id
                    old_cell = old_cells_by_id.get(new_cell.cell_id)
                    unchanged = (
                        old_cell is not None
                        and old_cell.form.serialize_tokens() == new_cell.form.serialize_tokens()
                        and tuple((m.role, m.etymon_id) for m in old_cell.form.morphs)
                        == tuple((m.role, m.etymon_id) for m in new_cell.form.morphs)
                    )
                    if unchanged and old_cell is not None:
                        final_cells.append(old_cell.model_copy(update={"is_citation": is_cit_flag}))
                        continue

                    src_form = old_cell.form if old_cell is not None else old_cit_form
                    final_cells.append(new_cell.model_copy(update={"is_citation": is_cit_flag}))
                    affected_form_ids.append(new_cell.form.form_id)
                    edges.append(
                        DerivationEdge(
                            edge_id=f"E_{safe_branch}_{step_order}_ANALOGY_{edge_counter}",
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.ANALOGY,
                            source_form_id=src_form.form_id,
                            target_form_id=new_cell.form.form_id,
                            source_slot_ids=tuple(s.slot_id for s in src_form.slots),
                            target_slot_ids=tuple(s.slot_id for s in new_cell.form.slots),
                            note=mig_note,
                        )
                    )
                    edge_counter += 1
                    emitted_mig_edges += 1

                if emitted_mig_edges == 0:
                    # Degenerate case where old and major templates had identical surface cells:
                    # still record migration on the citation cell so class reassignment is traceable.
                    cit_idx = next(
                        i for i, c in enumerate(raw_migrated.cells) if c.cell_id == target_cit_cell_id
                    )
                    new_cit = raw_migrated.cells[cit_idx].model_copy(update={"is_citation": True})
                    final_cells[cit_idx] = new_cit
                    affected_form_ids.append(new_cit.form.form_id)
                    edges.append(
                        DerivationEdge(
                            edge_id=f"E_{safe_branch}_{step_order}_ANALOGY_{edge_counter}",
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.ANALOGY,
                            source_form_id=old_cit_form.form_id,
                            target_form_id=new_cit.form.form_id,
                            source_slot_ids=tuple(s.slot_id for s in old_cit_form.slots),
                            target_slot_ids=tuple(s.slot_id for s in new_cit.form.slots),
                            note=mig_note,
                        )
                    )
                    edge_counter += 1

                final_migrated_par = raw_migrated.model_copy(
                    update={
                        "class_id": major_tpl.class_id,
                        "citation_cell_id": target_cit_cell_id,
                        "cells": tuple(final_cells),
                    }
                )
                final_cit_cell = next(
                    c for c in final_migrated_par.cells if c.cell_id == target_cit_cell_id
                )
                updated[cid] = entry.model_copy(
                    update={
                        "paradigm": final_migrated_par,
                        "citation_forms": (final_cit_cell.form,) + entry.citation_forms[1:],
                    }
                )
                _record_affected_concept(cid)
                migrated_in_cls += 1
                class_migrations_count += 1

    events: tuple[SimulationEventTruth, ...] = ()
    if affected_concepts:
        events = (
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="morphology",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_form_ids),
                details={
                    "operation": "analogical_leveling",
                    "strategy": strategy,
                    "leveled_concept_count": len(affected_concepts),
                    "leveled_form_count": len(affected_form_ids),
                    "contagion_boosted_count": contagion_boosted_count,
                    "leveled_classes": ",".join(sorted(leveled_classes)),
                    "class_migrations_count": class_migrations_count,
                },
            ),
        )

    return ParadigmEvolutionResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
    )


# ---------------------------------------------------------------------------
# Citation-Cell Shift (Romance accusative -> citation pattern)
# ---------------------------------------------------------------------------


def apply_citation_cell_shift(
    lexemes: Mapping[str, LexemeEntry],
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    target_pos: PartOfSpeech | None = None,
    target_cell_id: str | None = None,
    subset_fraction: float = 1.0,
    prefer_eroded_or_syncretized: bool = True,
    syllabify_fn: SyllabifyFn | None = None,
) -> ParadigmEvolutionResult:
    """Switch ``citation_cell_id`` on a declension class or lexical subset.

    Models the Romance accusative -> citation shift (e.g. ``nom_sg`` -> ``acc_sg``
    after nominative erosion or syncretism), emitting ``EdgeTag.CITATION_SHIFT``
    derivation edges and a ``SimulationEventTruth`` record.
    """
    if float(subset_fraction) <= 0.0:
        return ParadigmEvolutionResult(lexemes=dict(lexemes))

    # Identify eligible lexemes with multi-cell paradigms.
    eligible_by_pos: dict[PartOfSpeech, list[str]] = {}
    for cid in sorted(lexemes):
        entry = lexemes[cid]
        if entry.paradigm is None or len(entry.paradigm.cells) < 2:
            continue
        if target_pos is not None and entry.pos is not target_pos:
            continue
        if target_cell_id is not None:
            cell_ids = {c.cell_id for c in entry.paradigm.cells}
            if target_cell_id not in cell_ids or entry.paradigm.citation_cell_id == target_cell_id:
                continue
        eligible_by_pos.setdefault(entry.pos, []).append(cid)

    if not eligible_by_pos:
        return ParadigmEvolutionResult(lexemes=dict(lexemes))

    if target_pos is not None:
        chosen_pos = target_pos
    else:
        # Prefer NOUN (classic Romance nom_sg -> acc_sg) then VERB, ADJECTIVE, FUNCTION.
        pos_order = [
            p
            for p in (PartOfSpeech.NOUN, PartOfSpeech.VERB, PartOfSpeech.ADJECTIVE, PartOfSpeech.FUNCTION)
            if p in eligible_by_pos
        ]
        if len(pos_order) == 1:
            chosen_pos = pos_order[0]
        else:
            pos_weight_map = {
                PartOfSpeech.NOUN: 0.65,
                PartOfSpeech.VERB: 0.30,
                PartOfSpeech.ADJECTIVE: 0.04,
                PartOfSpeech.FUNCTION: 0.01,
            }
            weights = np.array([pos_weight_map[p] for p in pos_order], dtype=np.float64)
            weights /= float(np.sum(weights))
            chosen_pos = pos_order[int(rng.choice(len(pos_order), p=weights))]

    candidates = eligible_by_pos[chosen_pos]
    # Rank eroded / syncretized citation forms higher when taking a lexical subset.
    # Note (M7): Ranking reads live paradigm cells; under heavy Track-C lexical diffusion
    # noise, a skipped deletion rule on a boundary cell could slightly perturb erosion rank.
    if prefer_eroded_or_syncretized:
        def _erosion_priority(cid: str) -> tuple[int, int, str]:
            par = lexemes[cid].paradigm
            assert par is not None
            cit = next(c for c in par.cells if c.cell_id == par.citation_cell_id)
            cit_tokens = cit.form.serialize_tokens()
            syncretized = any(
                c.cell_id != par.citation_cell_id and c.form.serialize_tokens() == cit_tokens
                for c in par.cells
            )
            max_other_len = max(
                (len(c.form.slots) for c in par.cells if c.cell_id != par.citation_cell_id),
                default=len(cit.form.slots),
            )
            eroded = len(cit.form.slots) < max_other_len
            return (0 if (syncretized or eroded) else 1, len(cit.form.slots), cid)

        candidates = sorted(candidates, key=_erosion_priority)

    n_select = max(1, int(round(len(candidates) * min(1.0, max(0.0, float(subset_fraction))))))
    selected_cids = candidates[:n_select]

    # Pick consistent destination cell across the shifted class (e.g. acc_sg for nouns).
    sample_par = lexemes[selected_cids[0]].paradigm
    assert sample_par is not None
    non_cit_cells = [c.cell_id for c in sample_par.cells if c.cell_id != sample_par.citation_cell_id]
    if target_cell_id is not None:
        dest_cell_id = target_cell_id
    elif chosen_pos is PartOfSpeech.NOUN and "acc_sg" in non_cit_cells:
        dest_cell_id = "acc_sg"
    elif chosen_pos is PartOfSpeech.VERB and "pst_3sg" in non_cit_cells:
        dest_cell_id = "pst_3sg"
    else:
        dest_cell_id = non_cit_cells[int(rng.integers(0, len(non_cit_cells)))]

    safe_branch = sanitize_id_fragment(branch_id)
    event_id = f"EVT_CITSHIFT_{safe_branch}_{step_order}"

    updated: dict[str, LexemeEntry] = dict(lexemes)
    edges: list[DerivationEdge] = []
    affected_concepts: list[str] = []
    affected_forms: list[str] = []
    from_cells: set[str] = set()

    for idx, cid in enumerate(selected_cids):
        entry = lexemes[cid]
        par = entry.paradigm
        if par is None:
            continue
        cell_map = {c.cell_id: c for c in par.cells}
        if dest_cell_id not in cell_map or par.citation_cell_id == dest_cell_id:
            continue

        old_cit_cell = cell_map[par.citation_cell_id]
        new_cit_cell = cell_map[dest_cell_id]
        from_cells.add(par.citation_cell_id)

        shifted_form_id = validate_safe_identifier(
            f"F_{sanitize_id_fragment(new_cit_cell.form.variety_id)}_{sanitize_id_fragment(cid)}_{sanitize_id_fragment(dest_cell_id)}_cs{step_order}",
            field_name="form_id",
        )
        shifted_form = new_cit_cell.form.model_copy(
            update={
                "form_id": shifted_form_id,
                "cell_id": dest_cell_id,
            }
        )
        if syllabify_fn is not None:
            shifted_form = syllabify_fn(shifted_form)

        new_cells: list[ParadigmCell] = []
        for c in par.cells:
            if c.cell_id == dest_cell_id:
                new_cells.append(c.model_copy(update={"is_citation": True, "form": shifted_form}))
            else:
                new_cells.append(c.model_copy(update={"is_citation": False}))

        new_par = par.model_copy(
            update={
                "citation_cell_id": dest_cell_id,
                "cells": tuple(new_cells),
            }
        )
        updated[cid] = entry.model_copy(
            update={
                "citation_forms": (shifted_form,) + entry.citation_forms[1:],
                "paradigm": new_par,
            }
        )
        affected_concepts.append(cid)
        affected_forms.append(shifted_form.form_id)
        edges.append(
            DerivationEdge(
                edge_id=f"E_{safe_branch}_{step_order}_CITSHIFT_{idx}",
                branch_id=branch_id,
                event_id=event_id,
                tag=EdgeTag.CITATION_SHIFT,
                source_form_id=old_cit_cell.form.form_id,
                target_form_id=shifted_form.form_id,
                source_slot_ids=tuple(s.slot_id for s in old_cit_cell.form.slots),
                target_slot_ids=tuple(s.slot_id for s in shifted_form.slots),
                note=f"citation_shift:{par.citation_cell_id}->{dest_cell_id}",
            )
        )

    events: tuple[SimulationEventTruth, ...] = ()
    if affected_concepts:
        events = (
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="morphology",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_forms),
                details={
                    "operation": "citation_cell_shift",
                    "pos": chosen_pos.value,
                    "from_cell_id": ",".join(sorted(from_cells)),
                    "to_cell_id": dest_cell_id,
                    "shifted_count": len(affected_concepts),
                },
            ),
        )

    return ParadigmEvolutionResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
    )


__all__ = [
    "ADJECTIVE_CELL_SPECS",
    "FUNCTION_CELL_SPECS",
    "NOUN_CELL_SPECS",
    "VERB_CELL_SPECS",
    "ParadigmAffixSpec",
    "ParadigmEvolutionResult",
    "ParadigmTemplate",
    "ParadigmTemplateSet",
    "adapt_paradigm_templates_to_inventory",
    "apply_analogical_leveling",
    "apply_citation_cell_shift",
    "build_paradigm_templates",
    "inflect_stem",
    "initialize_paradigms",
    "leveling_resistance_multiplier",
    "resolve_policy_affix_tone",
]
