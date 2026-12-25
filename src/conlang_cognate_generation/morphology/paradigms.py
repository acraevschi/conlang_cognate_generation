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
from collections.abc import Callable, Collection, Mapping, Sequence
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
from conlang_cognate_generation.phonology.prosody import (
    chao_to_targets,
    is_checked_syllable,
    is_equipollent_syllable_tone_system,
    is_true_privative_zero_tone_system,
)
from conlang_cognate_generation.phonology.syllable import (
    SyllabificationGrammar,
    find_phonotactic_violations,
    is_skeleton_licit_for_grammar,
    syllabify_word,
)
from conlang_cognate_generation.priors.loader import BundledPriors
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    MorphologyProfile,
    NonEmptyStr,
    PartOfSpeech,
    SynthPhyloModel,
    ToneDomain,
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
    ("dat_sg", ("DAT", "SG"), False),
    ("gen_pl", ("GEN", "PL"), False),
    ("ins_sg", ("INS", "SG"), False),
    ("loc_pl", ("LOC", "PL"), False),
    ("nom_du", ("NOM", "DU"), False),
    ("obl_du", ("OBL", "DU"), False),
)

NOUN_FEATURE_CATALOG: Final[dict[str, tuple[str, tuple[str, ...], bool]]] = {
    "citation": ("citation", ("CIT",), True),
    **{spec[0]: spec for spec in NOUN_CELL_SPECS},
}

VERB_CELL_SPECS: Final[tuple[tuple[str, tuple[str, ...], bool], ...]] = (
    ("prs_3sg", ("PRS", "3SG"), True),
    ("prs_1sg", ("PRS", "1SG"), False),
    ("pst_3sg", ("PST", "3SG"), False),
    ("pfv", ("PFV",), False),
    ("imp_2sg", ("IMP", "2SG"), False),
    ("ptcp", ("PTCP",), False),
    ("prs_2sg", ("PRS", "2SG"), False),
    ("prs_pl", ("PRS", "PL"), False),
    ("pst_1sg", ("PST", "1SG"), False),
    ("pst_pl", ("PST", "PL"), False),
    ("fut_3sg", ("FUT", "3SG"), False),
    ("fut_pl", ("FUT", "PL"), False),
)

VERB_FEATURE_CATALOG: Final[dict[str, tuple[str, tuple[str, ...], bool]]] = {
    "citation": ("citation", ("CIT",), True),
    **{spec[0]: spec for spec in VERB_CELL_SPECS},
}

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

_ALL_INFLECTIONAL_CELL_IDS: Final[frozenset[str]] = frozenset(
    set(NOUN_FEATURE_CATALOG)
    | set(VERB_FEATURE_CATALOG)
    | {spec[0] for spec in ADJECTIVE_CELL_SPECS}
    | {spec[0] for spec in FUNCTION_CELL_SPECS}
)

_HIATUS_BUFFER_CONSONANTS: Final[tuple[str, ...]] = (
    "n",
    "j",
    "w",
    "m",
    "l",
    "r",
    "ɾ",
    "t",
    "s",
    "k",
    "h",
    "ʔ",
)


def _build_post_vowel_hiatus_allomorph(
    segments: tuple[str, ...],
    *,
    role: MorphRole,
    consonants: Sequence[str],
    grammar: SyllabificationGrammar | None = None,
) -> tuple[str, ...] | None:
    """Construct a hiatus-breaking ``post_vowel_segments`` allomorph for V-edge affixes.

    - For V-initial suffixes (``-ik``, ``-ak``, ``-ul``, ``-i``):
      * Multi-segment V+C... suffixes truncate the initial vowel (``-ik -> -k``, ``-ul -> -l``)
        whenever the resulting coda is licit under ``grammar``;
      * Bare ``-V`` (or when truncation would violate ``max_coda == 0``) inserts a glide/nasal
        hiatus buffer consonant from the inventory (``-i -> -ni`` / ``-ji`` / ``-wi``).
    - For V-final prefixes attaching to V-initial stems (``ka-``, ``a-``):
      * ``CV-`` truncates the final vowel (``ka- -> k-``); bare ``V-`` appends a buffer consonant.
    Returns ``None`` when the affix is already C-edged at the stem seam.
    """
    if not segments:
        return None
    clean_c = tuple(
        dict.fromkeys(
            canonicalize_bipa_token(c)
            for c in consonants
            if get_feature_vector(canonicalize_bipa_token(c))["syllabic"] == "-"
        )
    )
    clean_c_set = set(clean_c)

    if role is MorphRole.SUFFIX:
        if get_feature_vector(segments[0])["syllabic"] != "+":
            return None
        # Option 1: Initial-vowel truncation (-ik -> -k, -ul -> -l, -ika -> -ka) when licit.
        if len(segments) >= 2 and get_feature_vector(segments[1])["syllabic"] == "-":
            truncated = segments[1:]
            ends_in_bare_c = (
                len(truncated) == 1
                and get_feature_vector(truncated[0])["syllabic"] == "-"
            )
            if not (ends_in_bare_c and grammar is not None and grammar.max_coda == 0):
                return truncated
        # Option 2: Glide/nasal hiatus buffer consonant (-i -> -ni / -ji / -wi).
        if not clean_c:
            return None
        first_v = canonicalize_bipa_token(segments[0])
        fv0 = get_feature_vector(first_v)
        if fv0["high"] == "+" and fv0["back"] == "-":
            pref_order = ("n", "m", "w", "l", "r", "ɾ", "j", "t", "s", "k", "h", "ʔ")
        elif fv0["high"] == "+" and fv0["round"] == "+":
            pref_order = ("n", "j", "m", "l", "r", "ɾ", "w", "t", "s", "k", "h", "ʔ")
        else:
            pref_order = _HIATUS_BUFFER_CONSONANTS
        buf = next((c for c in pref_order if c in clean_c_set), clean_c[0])
        return (buf,) + segments

    if role is MorphRole.PREFIX:
        if get_feature_vector(segments[-1])["syllabic"] != "+":
            return None
        if len(segments) >= 2 and get_feature_vector(segments[-2])["syllabic"] == "-":
            return segments[:-1]
        if not clean_c:
            return None
        buf = next((c for c in _HIATUS_BUFFER_CONSONANTS if c in clean_c_set), clean_c[0])
        return segments + (buf,)

    return None


def _pick_default_epenthetic_tone_spec(
    tone_realization_map: Mapping[str, str] | None,
    *,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    existing_tones: Sequence[ToneAuto] = (),
) -> tuple[tuple[ToneLevelVal, ...], str, str | None] | None:
    """Pick a valid default active tone from ``tone_realization_map`` for epenthetic nuclei."""
    if tone_realization_map:
        checked_set = set(checked_tone_categories)
        unchecked = [
            (cat, chao)
            for cat, chao in sorted(tone_realization_map.items())
            if cat not in checked_set
            and not cat.upper().startswith("D")
            and is_chao_tone_token(chao)
        ]
        pool = unchecked or [
            (cat, chao)
            for cat, chao in sorted(tone_realization_map.items())
            if is_chao_tone_token(chao)
        ]
        if pool:
            def _score(item: tuple[str, str]) -> tuple[int, float, str]:
                cat, chao = item
                lvls = parse_chao_tone(chao)
                spread = max(lvls) - min(lvls)
                mean_dist = abs((sum(lvls) / float(len(lvls))) - 3.0)
                return (spread, mean_dist, cat)

            best_cat, best_chao = min(pool, key=_score)
            tgts = (
                tone_targets_map[best_cat]
                if (tone_targets_map is not None and best_cat in tone_targets_map)
                else chao_to_targets(best_chao)
            )
            return tgts, best_chao, best_cat
    for t in existing_tones:
        if t.surface_chao is not None:
            return t.targets, t.surface_chao, t.tone_category
    return None


def _is_omnisyllabic_tonal_context(
    form_tones: Sequence[ToneAuto],
    form_slots: Sequence[SegSlot],
    tone_realization_map: Mapping[str, str] | None,
    tone_domain: ToneDomain | None = None,
) -> bool:
    """Return True if an inserted vowel nucleus must receive a docked tone."""
    if not tone_realization_map and not form_tones:
        return False
    if tone_domain is ToneDomain.NONE:
        return False
    if is_equipollent_syllable_tone_system(tone_domain, tone_realization_map):
        return True
    if tone_domain in (
        ToneDomain.WORD_CULMINATIVE,
        ToneDomain.WORD_MELODY,
    ) or is_true_privative_zero_tone_system(tone_domain, tone_realization_map):
        return False
    if not form_tones:
        return False
    vowel_sids = {
        s.slot_id for s in form_slots if get_feature_vector(s.symbol)["syllabic"] == "+"
    }
    docked_sids = {t.docked_nucleus_slot_id for t in form_tones if t.docked_nucleus_slot_id}
    return bool(vowel_sids) and vowel_sids <= docked_sids


class NounFeatureState(SynthPhyloModel):
    """Compositional morphosyntactic feature state for nominal paradigms (1–12 cells)."""

    number: Literal["unmarked", "sg_pl", "sg_du_pl"] = "unmarked"
    core_case: Literal["direct_only", "nom_acc"] = "direct_only"
    peripheral_case: Literal["none", "gen", "gen_loc", "gen_loc_dat", "gen_loc_dat_ins"] = "none"
    plural_case: Literal["none", "obl", "obl_gen", "obl_gen_loc"] = "none"

    @model_validator(mode="after")
    def _sync_plural_case(self) -> NounFeatureState:
        if self.number == "unmarked" and self.plural_case != "none":
            object.__setattr__(self, "plural_case", "none")
        return self

    def active_cell_ids(self) -> tuple[str, ...]:
        """Return canonical ordered cell IDs licensed by this nominal feature state."""
        if (
            self.number == "unmarked"
            and self.core_case == "direct_only"
            and self.peripheral_case == "none"
        ):
            return ("citation",)

        cells: list[str] = ["nom_sg"]
        if self.core_case == "nom_acc":
            cells.append("acc_sg")
        if self.peripheral_case in ("gen", "gen_loc", "gen_loc_dat", "gen_loc_dat_ins"):
            cells.append("gen_sg")
        if self.peripheral_case in ("gen_loc", "gen_loc_dat", "gen_loc_dat_ins"):
            cells.append("loc_sg")
        if self.number in ("sg_pl", "sg_du_pl"):
            cells.append("nom_pl")
            if self.plural_case in ("obl", "obl_gen", "obl_gen_loc"):
                cells.append("obl_pl")
        if self.peripheral_case in ("gen_loc_dat", "gen_loc_dat_ins"):
            cells.append("dat_sg")
        if self.number in ("sg_pl", "sg_du_pl") and self.plural_case in ("obl_gen", "obl_gen_loc"):
            cells.append("gen_pl")
        if self.peripheral_case == "gen_loc_dat_ins":
            cells.append("ins_sg")
        if self.number in ("sg_pl", "sg_du_pl") and self.plural_case == "obl_gen_loc":
            cells.append("loc_pl")
        if self.number == "sg_du_pl":
            cells.append("nom_du")
            if self.core_case == "nom_acc" or self.plural_case != "none":
                cells.append("obl_du")
        return tuple(cells)

    @classmethod
    def for_cell_count(cls, num_cells: int) -> NounFeatureState:
        """Return canonical ``NounFeatureState`` yielding exactly ``num_cells`` (1..12) cells."""
        k = max(1, min(12, int(num_cells)))
        presets: dict[int, NounFeatureState] = {
            1: cls(number="unmarked", core_case="direct_only", peripheral_case="none", plural_case="none"),
            2: cls(number="unmarked", core_case="nom_acc", peripheral_case="none", plural_case="none"),
            3: cls(number="unmarked", core_case="nom_acc", peripheral_case="gen", plural_case="none"),
            4: cls(number="unmarked", core_case="nom_acc", peripheral_case="gen_loc", plural_case="none"),
            5: cls(number="sg_pl", core_case="nom_acc", peripheral_case="gen_loc", plural_case="none"),
            6: cls(number="sg_pl", core_case="nom_acc", peripheral_case="gen_loc", plural_case="obl"),
            7: cls(number="sg_pl", core_case="nom_acc", peripheral_case="gen_loc_dat", plural_case="obl"),
            8: cls(number="sg_pl", core_case="nom_acc", peripheral_case="gen_loc_dat", plural_case="obl_gen"),
            9: cls(number="sg_pl", core_case="nom_acc", peripheral_case="gen_loc_dat_ins", plural_case="obl_gen"),
            10: cls(number="sg_pl", core_case="nom_acc", peripheral_case="gen_loc_dat_ins", plural_case="obl_gen_loc"),
            11: cls(number="sg_du_pl", core_case="nom_acc", peripheral_case="gen_loc_dat_ins", plural_case="obl_gen"),
            12: cls(number="sg_du_pl", core_case="nom_acc", peripheral_case="gen_loc_dat_ins", plural_case="obl_gen_loc"),
        }
        return presets[k]

    @classmethod
    def from_cell_ids(cls, cell_ids: Sequence[str]) -> NounFeatureState:
        """Infer a matching ``NounFeatureState`` from a template's active cell IDs."""
        cset = set(cell_ids)
        if not cset or cset == {"citation"} or cset == {"nom_sg"}:
            return cls()
        number: Literal["unmarked", "sg_pl", "sg_du_pl"]
        if "nom_du" in cset or "obl_du" in cset:
            number = "sg_du_pl"
        elif "nom_pl" in cset or "obl_pl" in cset or "gen_pl" in cset or "loc_pl" in cset:
            number = "sg_pl"
        else:
            number = "unmarked"

        core_case: Literal["direct_only", "nom_acc"] = (
            "nom_acc" if "acc_sg" in cset else "direct_only"
        )

        peripheral_case: Literal["none", "gen", "gen_loc", "gen_loc_dat", "gen_loc_dat_ins"]
        if "ins_sg" in cset:
            peripheral_case = "gen_loc_dat_ins"
        elif "dat_sg" in cset:
            peripheral_case = "gen_loc_dat"
        elif "loc_sg" in cset:
            peripheral_case = "gen_loc"
        elif "gen_sg" in cset:
            peripheral_case = "gen"
        else:
            peripheral_case = "none"

        plural_case: Literal["none", "obl", "obl_gen", "obl_gen_loc"]
        if number == "unmarked":
            plural_case = "none"
        elif "loc_pl" in cset:
            plural_case = "obl_gen_loc"
        elif "gen_pl" in cset:
            plural_case = "obl_gen"
        elif "obl_pl" in cset:
            plural_case = "obl"
        else:
            plural_case = "none"

        return cls(
            number=number,
            core_case=core_case,
            peripheral_case=peripheral_case,
            plural_case=plural_case,
        )


class VerbFeatureState(SynthPhyloModel):
    """Compositional morphosyntactic feature state for verbal paradigms (1–12 cells)."""

    tense: Literal["nonpast", "prs_pst", "prs_pst_fut"] = "nonpast"
    aspect: Literal["unmarked", "pfv"] = "unmarked"
    person_number: Literal["3sg_only", "1sg_3sg", "123sg_pl"] = "3sg_only"
    mood_nonfinite: Literal["finite_only", "imp", "imp_ptcp"] = "finite_only"

    def active_cell_ids(self) -> tuple[str, ...]:
        """Return canonical ordered cell IDs licensed by this verbal feature state."""
        if (
            self.tense == "nonpast"
            and self.aspect == "unmarked"
            and self.person_number == "3sg_only"
            and self.mood_nonfinite == "finite_only"
        ):
            return ("citation",)

        cells: list[str] = ["prs_3sg"]
        if self.person_number in ("1sg_3sg", "123sg_pl"):
            cells.append("prs_1sg")
        if self.tense in ("prs_pst", "prs_pst_fut"):
            cells.append("pst_3sg")
        if self.aspect == "pfv":
            cells.append("pfv")
        if self.mood_nonfinite in ("imp", "imp_ptcp"):
            cells.append("imp_2sg")
        if self.mood_nonfinite == "imp_ptcp":
            cells.append("ptcp")
        if self.person_number == "123sg_pl":
            cells.extend(("prs_2sg", "prs_pl"))
            if self.tense in ("prs_pst", "prs_pst_fut"):
                cells.extend(("pst_1sg", "pst_pl"))
        if self.tense == "prs_pst_fut":
            cells.append("fut_3sg")
            if self.person_number == "123sg_pl":
                cells.append("fut_pl")
        return tuple(cells)

    @classmethod
    def for_cell_count(cls, num_cells: int) -> VerbFeatureState:
        """Return canonical ``VerbFeatureState`` yielding exactly ``num_cells`` (1..12) cells."""
        k = max(1, min(12, int(num_cells)))
        presets: dict[int, VerbFeatureState] = {
            1: cls(tense="nonpast", aspect="unmarked", person_number="3sg_only", mood_nonfinite="finite_only"),
            2: cls(tense="nonpast", aspect="unmarked", person_number="1sg_3sg", mood_nonfinite="finite_only"),
            3: cls(tense="prs_pst", aspect="unmarked", person_number="1sg_3sg", mood_nonfinite="finite_only"),
            4: cls(tense="prs_pst", aspect="pfv", person_number="1sg_3sg", mood_nonfinite="finite_only"),
            5: cls(tense="prs_pst", aspect="pfv", person_number="1sg_3sg", mood_nonfinite="imp"),
            6: cls(tense="prs_pst", aspect="pfv", person_number="1sg_3sg", mood_nonfinite="imp_ptcp"),
            7: cls(tense="prs_pst_fut", aspect="pfv", person_number="1sg_3sg", mood_nonfinite="imp_ptcp"),
            8: cls(tense="prs_pst", aspect="pfv", person_number="123sg_pl", mood_nonfinite="finite_only"),
            9: cls(tense="prs_pst", aspect="pfv", person_number="123sg_pl", mood_nonfinite="imp"),
            10: cls(tense="prs_pst", aspect="pfv", person_number="123sg_pl", mood_nonfinite="imp_ptcp"),
            11: cls(tense="prs_pst_fut", aspect="pfv", person_number="123sg_pl", mood_nonfinite="imp"),
            12: cls(tense="prs_pst_fut", aspect="pfv", person_number="123sg_pl", mood_nonfinite="imp_ptcp"),
        }
        return presets[k]

    @classmethod
    def from_cell_ids(cls, cell_ids: Sequence[str]) -> VerbFeatureState:
        """Infer a matching ``VerbFeatureState`` from a template's active cell IDs."""
        cset = set(cell_ids)
        if not cset or cset == {"citation"} or cset == {"prs_3sg"}:
            return cls()
        tense: Literal["nonpast", "prs_pst", "prs_pst_fut"]
        if "fut_3sg" in cset or "fut_pl" in cset:
            tense = "prs_pst_fut"
        elif "pst_3sg" in cset or "pst_1sg" in cset or "pst_pl" in cset:
            tense = "prs_pst"
        else:
            tense = "nonpast"

        aspect: Literal["unmarked", "pfv"] = "pfv" if "pfv" in cset else "unmarked"

        person_number: Literal["3sg_only", "1sg_3sg", "123sg_pl"]
        if any(c in cset for c in ("prs_2sg", "prs_pl", "pst_1sg", "pst_pl", "fut_pl")):
            person_number = "123sg_pl"
        elif "prs_1sg" in cset:
            person_number = "1sg_3sg"
        else:
            person_number = "3sg_only"

        mood_nonfinite: Literal["finite_only", "imp", "imp_ptcp"]
        if "ptcp" in cset:
            mood_nonfinite = "imp_ptcp"
        elif "imp_2sg" in cset:
            mood_nonfinite = "imp"
        else:
            mood_nonfinite = "finite_only"

        return cls(
            tense=tense,
            aspect=aspect,
            person_number=person_number,
            mood_nonfinite=mood_nonfinite,
        )


class PosComplexityMetrics(SynthPhyloModel):
    """Quantitative E-complexity, I-complexity, and phonological syncretism summary for one POS."""

    pos: PartOfSpeech
    num_cells: int = Field(ge=1)
    e_score: float = Field(ge=0.0)
    active_classes: int = Field(ge=0)
    class_entropy: float = Field(ge=0.0)
    stem_allomorphy_rate: float = Field(ge=0.0, le=1.0)
    i_score: float = Field(ge=0.0)
    homophonous_cell_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    eroded_cell_ids: tuple[NonEmptyStr, ...] = ()


class ParadigmAffixSpec(SynthPhyloModel):
    """Specification of one paradigm cell's inflectional affix and fusional effects."""

    cell_id: NonEmptyStr
    features: tuple[NonEmptyStr, ...] = ()
    is_citation: bool = False
    role: MorphRole = MorphRole.SUFFIX
    etymon_id: NonEmptyStr
    segments: tuple[NonEmptyStr, ...] = ()
    post_vowel_segments: tuple[NonEmptyStr, ...] | None = None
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
    cells: tuple[ParadigmAffixSpec, ...] = Field(min_length=1, max_length=16)


class ParadigmTemplateSet(SynthPhyloModel):
    """Complete POS-keyed set of active paradigm templates for one variety/lineage."""

    profile: MorphologyProfile
    templates: dict[PartOfSpeech, ParadigmTemplate]
    class_templates: dict[PartOfSpeech, tuple[ParadigmTemplate, ...]] = Field(default_factory=dict)
    affix_tone_policy: AffixTonePolicy = AffixTonePolicy.TONELESS
    noun_features: NounFeatureState | None = None
    verb_features: VerbFeatureState | None = None
    retired_cells: dict[PartOfSpeech, tuple[NonEmptyStr, ...]] = Field(default_factory=dict)
    gained_cell_history: dict[PartOfSpeech, dict[NonEmptyStr, tuple[NonEmptyStr, float]]] = Field(
        default_factory=dict
    )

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
        if self.noun_features is None and PartOfSpeech.NOUN in synced_templates:
            object.__setattr__(
                self,
                "noun_features",
                NounFeatureState.from_cell_ids(
                    [c.cell_id for c in synced_templates[PartOfSpeech.NOUN].cells]
                ),
            )
        if self.verb_features is None and PartOfSpeech.VERB in synced_templates:
            object.__setattr__(
                self,
                "verb_features",
                VerbFeatureState.from_cell_ids(
                    [c.cell_id for c in synced_templates[PartOfSpeech.VERB].cells]
                ),
            )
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
    leveled_concept_ids: tuple[NonEmptyStr, ...] = ()
    migrated_concept_ids: tuple[NonEmptyStr, ...] = ()


class ParadigmFeatureEvolutionResult(SynthPhyloModel):
    """Result bundle returned by diachronic morphosyntactic feature evolution."""

    lexemes: dict[NonEmptyStr, LexemeEntry]
    templates: ParadigmTemplateSet
    edges: tuple[DerivationEdge, ...] = ()
    events: tuple[SimulationEventTruth, ...] = ()
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()


def _is_affix_skeleton_allowed_by_grammar(
    skeleton: str,
    grammar: SyllabificationGrammar | None,
) -> bool:
    """Return True iff affix ``skeleton`` (including bare ``C`` when codas are allowed) is licit."""
    if not skeleton:
        return False
    if grammar is None:
        return True
    if skeleton == "C":
        return grammar.max_coda >= 1
    if "V" not in skeleton:
        return False
    if grammar.max_coda == 0 and not skeleton.endswith("V"):
        return False
    return is_skeleton_licit_for_grammar(skeleton, grammar)


def _sample_distinct_affix_segments(
    skeletons: Sequence[str],
    consonants: Sequence[str],
    vowels: Sequence[str],
    used_affixes: set[tuple[str, ...]],
    rng: np.random.Generator,
    *,
    priors: BundledPriors | None = None,
    grammar: SyllabificationGrammar | None = None,
) -> tuple[str, ...]:
    """Sample a phonotactically weighted affix avoiding collisions with ``used_affixes``."""
    phonotactic = priors.phonotactic if priors is not None else None
    eff_skels: Sequence[str] = skeletons
    if grammar is not None:
        filtered = tuple(
            s for s in skeletons if _is_affix_skeleton_allowed_by_grammar(s, grammar)
        )
        if filtered:
            eff_skels = filtered
        else:
            eff_skels = ("CV", "V") if grammar.max_onset >= 1 else ("V",)
    for _ in range(64):
        skel = eff_skels[int(rng.integers(0, len(eff_skels)))]
        segs = generate_phonotactic_segments(
            skel,
            consonants,
            vowels,
            rng,
            phonotactic=phonotactic,
            grammar=grammar,
        )
        if segs not in used_affixes:
            used_affixes.add(segs)
            return segs
    # Fallback lengthen to CV first (stays length <= 2 for fusional classes), then CVC/CVCV.
    fb_list = ("CV", "CVCV") if (grammar is not None and grammar.max_coda == 0) else ("CV", "CVC")
    for fallback_skel in fb_list:
        for _ in range(64):
            segs = generate_phonotactic_segments(
                fallback_skel, consonants, vowels, rng, phonotactic=None, grammar=grammar
            )
            if segs not in used_affixes:
                used_affixes.add(segs)
                return segs
    segs = generate_phonotactic_segments("CV", consonants, vowels, rng, phonotactic=None, grammar=grammar)
    used_affixes.add(segs)
    return segs


_AFFIX_LEVEL_CHAO: Final[dict[ToneLevelVal, str]] = {"H": "⁵", "M": "³", "L": "¹"}


def _is_privative_tone_system_par(
    tone_realization_map: Mapping[str, str] | None,
    tone_domain: ToneDomain | None = None,
) -> bool:
    """Return True when the active tone system is privative/culminative (<=1 overt contour, unaccented = zero ToneAuto)."""
    if not tone_realization_map:
        return tone_domain in (ToneDomain.SYLLABLE_PRIVATIVE, ToneDomain.WORD_CULMINATIVE)
    overt_count = sum(1 for v in tone_realization_map.values() if str(v).strip())
    if overt_count > 1:
        return False
    if is_true_privative_zero_tone_system(tone_domain, tone_realization_map):
        return True
    if tone_domain is ToneDomain.WORD_CULMINATIVE:
        return True
    return len(tone_realization_map) == 1 and "H" in tone_realization_map


def _pick_level_tone_for_target(
    desired_target: ToneLevelVal,
    smooth_cats: Sequence[str],
    tone_realization_map: Mapping[str, str],
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    *,
    tone_domain: ToneDomain | None = None,
) -> tuple[tuple[ToneLevelVal, ...] | None, str | None, str | None]:
    """Select a declared smooth category matching ``desired_target``; never emit undeclared Chao."""
    if _is_privative_tone_system_par(tone_realization_map, tone_domain):
        if desired_target != "H":
            return None, None, None
        for cat in smooth_cats:
            if cat == "H" and is_chao_tone_token(tone_realization_map[cat]):
                chao = tone_realization_map[cat]
                tgts: tuple[ToneLevelVal, ...] = (
                    tone_targets_map[cat]
                    if tone_targets_map is not None and cat in tone_targets_map
                    else chao_to_targets(chao)
                )
                return tgts, chao, cat
        return None, None, None

    for cat in smooth_cats:
        chao = tone_realization_map[cat]
        if not is_chao_tone_token(chao):
            continue
        tgts = (
            tone_targets_map[cat]
            if tone_targets_map is not None and cat in tone_targets_map
            else chao_to_targets(chao)
        )
        if tgts == (desired_target,):
            return tgts, chao, cat

    # Fall back to the closest declared smooth category in tone_realization_map (closed inventory!).
    valid_smooth = [c for c in smooth_cats if is_chao_tone_token(tone_realization_map[c])]
    if not valid_smooth:
        return None, None, None
    goal_pitch = 5.0 if desired_target == "H" else (3.0 if desired_target == "M" else 1.0)

    def _dist_key(cat: str) -> tuple[int, float, int, str]:
        chao = tone_realization_map[cat]
        lvls = parse_chao_tone(chao)
        is_non_level = 0 if len(set(lvls)) <= 1 else 1
        mean_p = sum(lvls) / float(len(lvls))
        span = max(lvls) - min(lvls)
        return (is_non_level, abs(mean_p - goal_pitch), span, cat)

    best_cat = min(valid_smooth, key=_dist_key)
    best_chao = tone_realization_map[best_cat]
    best_tgts = (
        tone_targets_map[best_cat]
        if tone_targets_map is not None and best_cat in tone_targets_map
        else chao_to_targets(best_chao)
    )
    return best_tgts, best_chao, best_cat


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
    tone_domain: ToneDomain | None = None,
) -> tuple[tuple[ToneLevelVal, ...] | None, str | None, str | None]:
    """Deterministically resolve an affix's ``(targets, surface_chao, tone_category)`` per ``AffixTonePolicy``."""
    if not tone_realization_map or affix_policy is AffixTonePolicy.TONELESS:
        return None, None, None

    all_cats = tuple(sorted(c for c in tone_realization_map if is_chao_tone_token(tone_realization_map[c])))
    if not all_cats:
        return None, None, None
    checked_set = set(checked_tone_categories) & set(all_cats)
    smooth_cats = tuple(
        c for c in all_cats if c not in checked_set and not c.upper().startswith("D")
    ) or all_cats

    is_priv = _is_privative_tone_system_par(tone_realization_map, tone_domain)

    if affix_policy is AffixTonePolicy.DEFAULT_LOW:
        if is_priv:
            # Privative H/Ø systems: unmarked default affix carries zero ToneAuto (never '¹¹' or 'H').
            return None, None, None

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
            edge_target,
            smooth_cats,
            tone_realization_map,
            tone_targets_map,
            tone_domain=tone_domain,
        )

    # AffixTonePolicy.POLAR
    if stem_form is None:
        return None, None, None
    desired: ToneLevelVal = "L" if edge_target == "H" else "H"
    return _pick_level_tone_for_target(
        desired,
        smooth_cats,
        tone_realization_map,
        tone_targets_map,
        tone_domain=tone_domain,
    )


def _pick_optional_affix_tone(
    segments: Sequence[str],
    tone_realization_map: Mapping[str, str] | None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    rng: np.random.Generator | None = None,
    *,
    affix_tone_policy: AffixTonePolicy | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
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
        tone_domain=tone_domain,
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
    grammar: SyllabificationGrammar | None = None,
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
    eff_domain: ToneDomain | None = (
        getattr(inventory, "tone_domain", None) if inventory is not None else None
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
            noun_features=NounFeatureState.for_cell_count(1),
            verb_features=VerbFeatureState.for_cell_count(1),
            retired_cells={},
        )

    noun_feature_state = NounFeatureState.for_cell_count(morphology_config.noun_paradigm_cells)
    verb_feature_state = VerbFeatureState.for_cell_count(morphology_config.verb_paradigm_cells)
    pos_cell_plans: dict[PartOfSpeech, tuple[tuple[str, tuple[str, ...], bool], ...]] = {
        PartOfSpeech.NOUN: tuple(NOUN_FEATURE_CATALOG[c] for c in noun_feature_state.active_cell_ids()),
        PartOfSpeech.VERB: tuple(VERB_FEATURE_CATALOG[c] for c in verb_feature_state.active_cell_ids()),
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
            # Cap pure vowel-initial (V / VC) suffixes per template to <= 30% of non-empty suffixes
            # to balance suffix shapes toward CV / C / CVC and minimize stem-affix vowel hiatus.
            if pos is PartOfSpeech.FUNCTION:
                est_non_empty_suffixes = 0
            elif profile is MorphologyProfile.AGGLUTINATIVE and not is_archaic:
                est_non_empty_suffixes = max(0, len(raw_cells) - 1)
            elif pos is PartOfSpeech.ADJECTIVE or (
                profile is MorphologyProfile.AGGLUTINATIVE and is_archaic
            ):
                est_non_empty_suffixes = max(0, len(raw_cells) - 1)
            else:
                est_non_empty_suffixes = len(raw_cells)
            max_v_initial_suffixes = int(math.floor(0.30 * float(est_non_empty_suffixes)))
            v_initial_suffixes_used = 0
            can_use_c_initial = grammar is None or grammar.max_onset >= 1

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
                        # Balanced CV / CVC / C agglutinative suffixes (<= 30% V/VC); occasional verb prefix.
                        if pos is PartOfSpeech.VERB and cell_id in ("pfv", "pst_3sg") and float(rng.random()) < 0.25:
                            role = MorphRole.PREFIX
                            skels: tuple[str, ...] = ("CV", "CV", "V")
                        else:
                            role = MorphRole.SUFFIX
                            allow_v_init = (v_initial_suffixes_used < max_v_initial_suffixes) or not can_use_c_initial
                            if grammar is not None and grammar.max_coda == 0:
                                skels = ("CV", "CV", "CV", "V") if allow_v_init else ("CV",)
                            else:
                                skels = (
                                    ("CV", "CV", "CVC", "C", "VC", "V")
                                    if allow_v_init
                                    else ("CV", "CV", "CVC", "C")
                                )
                        segs = _sample_distinct_affix_segments(
                            skels, clean_c, clean_v, used_affixes, rng, priors=priors, grammar=grammar
                        )
                        if (
                            role is MorphRole.SUFFIX
                            and segs
                            and get_feature_vector(segs[0])["syllabic"] == "+"
                        ):
                            v_initial_suffixes_used += 1
                    t_targets, t_chao, t_cat = _pick_optional_affix_tone(
                        segs,
                        eff_tone_map,
                        tone_targets_map,
                        rng,
                        affix_tone_policy=eff_policy,
                        checked_tone_categories=eff_checked,
                        tone_domain=eff_domain,
                    )
                    pv_segs = _build_post_vowel_hiatus_allomorph(
                        segs, role=role, consonants=clean_c, grammar=grammar
                    )
                    cell_specs.append(
                        ParadigmAffixSpec(
                            cell_id=cell_id,
                            features=features,
                            is_citation=is_citation,
                            role=role,
                            etymon_id=affix_etymon,
                            segments=segs,
                            post_vowel_segments=pv_segs,
                            tone_targets=t_targets,
                            surface_chao=t_chao,
                            tone_category=t_cat,
                            fusional_metaphony="none",
                            early_fuse=False,
                        )
                    )
                else:
                    # FUSIONAL profile (all classes) or AGGLUTINATIVE cls_archaic:
                    # short 1-2 segment -CV / -C / -V / -VC endings (<= 30% pure V/VC) with metaphony & fusion.
                    role = MorphRole.SUFFIX
                    allow_v_init = (v_initial_suffixes_used < max_v_initial_suffixes) or not can_use_c_initial
                    if is_citation and (
                        pos is PartOfSpeech.ADJECTIVE
                        or (profile is MorphologyProfile.AGGLUTINATIVE and is_archaic)
                    ):
                        segs = ()
                        metaphony: Literal["none", "front", "raise", "round"] = "none"
                        early_fuse = False
                    elif is_citation:
                        if grammar is not None and grammar.max_coda == 0:
                            cit_skels: tuple[str, ...] = ("CV", "CV", "V") if allow_v_init else ("CV",)
                        elif grammar is not None and grammar.max_coda < 2:
                            cit_skels = (
                                ("CV", "C", "V", "VC") if allow_v_init else ("CV", "C")
                            )
                        else:
                            cit_skels = (
                                (("CV", "C", "V") if is_archaic else ("CV", "C", "V", "VC"))
                                if allow_v_init
                                else ("CV", "C")
                            )
                        segs = _sample_distinct_affix_segments(
                            cit_skels, clean_c, clean_v, used_affixes, rng, priors=priors, grammar=grammar
                        )
                        if segs and get_feature_vector(segs[0])["syllabic"] == "+":
                            v_initial_suffixes_used += 1
                        metaphony = "none"
                        early_fuse = False
                    else:
                        if grammar is not None and grammar.max_coda == 0:
                            obl_skels: tuple[str, ...] = ("CV", "CV", "V") if allow_v_init else ("CV",)
                        elif grammar is not None and grammar.max_coda < 2:
                            obl_skels = (
                                ("CV", "CV", "C", "V", "VC") if allow_v_init else ("CV", "C")
                            )
                        else:
                            obl_skels = (
                                (
                                    ("CV", "C", "V")
                                    if (is_archaic and profile is MorphologyProfile.FUSIONAL)
                                    else ("CV", "C", "CV", "VC", "V")
                                )
                                if allow_v_init
                                else ("CV", "C")
                            )
                        segs = _sample_distinct_affix_segments(
                            obl_skels, clean_c, clean_v, used_affixes, rng, priors=priors, grammar=grammar
                        )
                        if segs and get_feature_vector(segs[0])["syllabic"] == "+":
                            v_initial_suffixes_used += 1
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
                        tone_domain=eff_domain,
                    )
                    pv_segs = _build_post_vowel_hiatus_allomorph(
                        segs, role=role, consonants=clean_c, grammar=grammar
                    )
                    cell_specs.append(
                        ParadigmAffixSpec(
                            cell_id=cell_id,
                            features=features,
                            is_citation=is_citation,
                            role=role,
                            etymon_id=affix_etymon,
                            segments=segs,
                            post_vowel_segments=pv_segs,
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
        noun_features=noun_feature_state,
        verb_features=verb_feature_state,
        retired_cells={},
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


def sync_paradigm_templates_to_modal_live_affixes(
    templates: ParadigmTemplateSet,
    lexemes: Mapping[str, LexemeEntry],
    *,
    agreement_threshold: float = 0.75,
    min_observations: int = 3,
) -> ParadigmTemplateSet:
    """Sync productive class suffix/prefix templates to modal live affix shapes when ``>= 75%`` agree.

    Inspects only clean (non-fieldwork, non-loan) live paradigm cells per ``(pos, class_id)``
    so Track A/B/C stay CRN-invariant while templates reflect actual surviving surface affixes.
    """
    if not lexemes:
        return templates

    new_templates: dict[PartOfSpeech, ParadigmTemplate] = {}
    new_class_templates: dict[PartOfSpeech, tuple[ParadigmTemplate, ...]] = {}
    any_changed = False

    for pos in templates.templates:
        orig_classes = templates.classes_for_pos(pos)
        updated_classes: list[ParadigmTemplate] = []
        for tmpl in orig_classes:
            cls_entries = [
                ent
                for ent in lexemes.values()
                if ent.pos is pos
                and ent.paradigm is not None
                and ent.paradigm.class_id == tmpl.class_id
            ]
            if len(cls_entries) < min_observations:
                updated_classes.append(tmpl)
                continue

            new_cells: list[ParadigmAffixSpec] = []
            tmpl_changed = False
            for spec in tmpl.cells:
                if not spec.segments and not spec.post_vowel_segments:
                    new_cells.append(spec)
                    continue
                c_obs: Counter[tuple[str, ...]] = Counter()
                v_obs: Counter[tuple[str, ...]] = Counter()
                all_obs: Counter[tuple[str, ...]] = Counter()
                for ent in cls_entries:
                    par = ent.paradigm
                    assert par is not None
                    cell = next((c for c in par.cells if c.cell_id == spec.cell_id), None)
                    if cell is None:
                        continue
                    cf = cell.form
                    if cf.is_loan or "fieldwork" in cf.noise_channels or cf.has_noise:
                        continue
                    aff_mids = {
                        m.morph_id
                        for m in cf.morphs
                        if m.role is spec.role
                        and (m.etymon_id == spec.etymon_id or m.gloss == spec.cell_id)
                    }
                    aff_syms = tuple(s.symbol for s in cf.slots if s.morph_id in aff_mids)
                    stem_slots = [s for s in cf.slots if s.morph_id not in aff_mids]
                    if not stem_slots:
                        continue
                    edge_slot = stem_slots[0] if spec.role is MorphRole.PREFIX else stem_slots[-1]
                    all_obs[aff_syms] += 1
                    if get_feature_vector(edge_slot.symbol)["syllabic"] == "+":
                        v_obs[aff_syms] += 1
                    else:
                        c_obs[aff_syms] += 1

                new_c = spec.segments
                new_pv = spec.post_vowel_segments
                c_total = sum(c_obs.values())
                v_total = sum(v_obs.values())
                all_total = sum(all_obs.values())

                if c_total >= min_observations:
                    modal_c, cnt_c = c_obs.most_common(1)[0]
                    if (cnt_c / float(c_total)) >= agreement_threshold:
                        new_c = modal_c
                elif all_total >= min_observations and spec.post_vowel_segments is None:
                    modal_a, cnt_a = all_obs.most_common(1)[0]
                    if (cnt_a / float(all_total)) >= agreement_threshold:
                        new_c = modal_a

                if v_total >= min_observations:
                    modal_v, cnt_v = v_obs.most_common(1)[0]
                    if (cnt_v / float(v_total)) >= agreement_threshold:
                        new_pv = modal_v if modal_v != new_c else None
                elif new_pv == new_c:
                    new_pv = None

                if new_c != spec.segments or new_pv != spec.post_vowel_segments:
                    tmpl_changed = True
                    new_cells.append(
                        spec.model_copy(
                            update={
                                "segments": new_c,
                                "post_vowel_segments": new_pv,
                            }
                        )
                    )
                else:
                    new_cells.append(spec)
            if tmpl_changed:
                any_changed = True
                updated_classes.append(tmpl.model_copy(update={"cells": tuple(new_cells)}))
            else:
                updated_classes.append(tmpl)

        new_class_templates[pos] = tuple(updated_classes)
        new_templates[pos] = updated_classes[0]

    if not any_changed:
        return templates
    return ParadigmTemplateSet(
        profile=templates.profile,
        templates=new_templates,
        class_templates=new_class_templates,
        affix_tone_policy=templates.affix_tone_policy,
        noun_features=templates.noun_features,
        verb_features=templates.verb_features,
        retired_cells=dict(templates.retired_cells),
        gained_cell_history={
            p: dict(h) for p, h in templates.gained_cell_history.items()
        },
    )


def evolve_paradigm_templates_by_rule(
    templates: ParadigmTemplateSet,
    rule: Any,
    *,
    inventory: Any | None = None,
    grammar: SyllabificationGrammar | None = None,
    prosody_cfg: Any | None = None,
    tone_map: Mapping[str, str] | None = None,
    stress_system: str | None = None,
    live_lexemes: Mapping[str, LexemeEntry] | None = None,
) -> ParadigmTemplateSet:
    """Deterministically evolve every ``ParadigmAffixSpec`` through an executed sound rule.

    Applies ``apply_rule_to_form`` to disyllabic prosodically-stressed dummy C-stems and
    V-stems (e.g. ``ˈp a t a k - <affix>`` / ``ˈp a t a - <affix>`` respecting the node's
    active ``stress_system``) so ``@unstressed``, ``V C _ #`` apocope, and ``V _`` lenition
    fire on suffix templates identically to real multi-syllable stems. Optionally syncs
    productive class templates to modal surviving live affix shapes (``>= 75%`` agreement).
    """
    from conlang_cognate_generation.phonology.rules import apply_rule_to_form

    has_any_affix = any(
        bool(cell.segments) or bool(cell.post_vowel_segments)
        for pos in templates.templates
        for tmpl in templates.classes_for_pos(pos)
        for cell in tmpl.cells
    )
    if not has_any_affix:
        return templates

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
    inv_cons_set = set(inv_cons)
    inv_vows_set = set(inv_vows)

    c_prefs = [c for c in ("p", "t", "k", "n", "m", "s", "l") if c in inv_cons_set]
    if not c_prefs:
        c_prefs = list(inv_cons) or ["p", "t", "k"]
    c1_dum = c_prefs[0]
    c2_dum = c_prefs[1] if len(c_prefs) >= 2 else c_prefs[0]
    c3_dum = c_prefs[2] if len(c_prefs) >= 3 else c_prefs[0]
    v_dum = next(
        (v for v in ("a", "o", "e", "u", "i", "ə") if v in inv_vows_set),
        inv_vows[0] if inv_vows else "a",
    )

    eff_stress_sys = (
        stress_system
        if stress_system is not None
        else (
            str(getattr(prosody_cfg, "stress_system", "initial"))
            if prosody_cfg is not None
            else "initial"
        )
    )

    eff_tone_map: dict[str, str] | None = (
        dict(tone_map)
        if tone_map is not None
        else (
            dict(getattr(inventory, "tone_realization_map", {}) or {})
            if inventory is not None and getattr(inventory, "is_tonal", False)
            else None
        )
    )

    def _run_dummy_evolution(
        affix_segs: tuple[str, ...],
        *,
        role: MorphRole,
        v_edge_stem: bool,
        early_fuse: bool,
        cell_tone_targets: tuple[ToneLevelVal, ...] | None,
        cell_surface_chao: str | None,
        cell_tone_category: str | None,
    ) -> tuple[
        tuple[str, ...],
        tuple[ToneLevelVal, ...] | None,
        str | None,
        str | None,
    ]:
        if not affix_segs:
            return (), None, None, None

        # Avoid accidental gemination at the dummy stem-affix seam.
        edge_affix_sym = affix_segs[-1] if role is MorphRole.PREFIX else affix_segs[0]
        c_edge = c3_dum
        if c_edge == edge_affix_sym and len(c_prefs) >= 2:
            c_edge = next((c for c in c_prefs if c != edge_affix_sym), c_edge)

        if role is MorphRole.PREFIX:
            stem_syms = (
                (v_dum, c2_dum, v_dum, c_edge)
                if v_edge_stem
                else (c_edge, v_dum, c2_dum, v_dum)
            )
            stem_stress_local_idx = 0 if v_edge_stem else 1
        else:
            stem_syms = (
                (c1_dum, v_dum, c2_dum, v_dum)
                if v_edge_stem
                else (c1_dum, v_dum, c2_dum, v_dum, c_edge)
            )
            stem_stress_local_idx = 1

        stem_morph = Morph(
            morph_id="M_DUM_STEM",
            etymon_id="ETY_DUM_STEM",
            role=MorphRole.ROOT,
        )
        affix_morph = Morph(
            morph_id="M_DUM_AFFIX",
            etymon_id="ETY_DUM_AFFIX",
            role=role,
        )
        stem_slots = [
            SegSlot(
                slot_id=f"S_DUM_ST_{i}",
                symbol=sym,
                morph_id="M_DUM_STEM",
                origin_etymon_id="ETY_DUM_STEM",
            )
            for i, sym in enumerate(stem_syms)
        ]
        affix_slots: list[SegSlot] = []
        tones: list[ToneAuto] = []
        t_idx = 0
        for i, sym in enumerate(affix_segs):
            sid = f"S_DUM_AF_{i}"
            affix_slots.append(
                SegSlot(
                    slot_id=sid,
                    symbol=sym,
                    morph_id="M_DUM_AFFIX",
                    origin_etymon_id="ETY_DUM_AFFIX",
                )
            )
            if (
                cell_surface_chao is not None
                and cell_tone_targets is not None
                and get_feature_vector(sym)["syllabic"] == "+"
            ):
                tones.append(
                    ToneAuto(
                        tone_id=f"T_DUM_AF_{t_idx}",
                        targets=cell_tone_targets,
                        docked_nucleus_slot_id=sid,
                        surface_chao=cell_surface_chao,
                        tone_category=cell_tone_category,
                    )
                )
                t_idx += 1

        if role is MorphRole.PREFIX:
            all_slots = tuple(affix_slots + stem_slots)
            all_morphs = (affix_morph, stem_morph)
            boundaries = (
                ()
                if early_fuse
                else (
                    BoundarySlot(
                        boundary_id="B_DUM_SEAM",
                        symbol="-",
                        after_slot_index=len(affix_slots) - 1,
                        left_morph_id="M_DUM_AFFIX",
                        right_morph_id="M_DUM_STEM",
                    ),
                )
            )
        else:
            all_slots = tuple(stem_slots + affix_slots)
            all_morphs = (stem_morph, affix_morph)
            boundaries = (
                ()
                if early_fuse
                else (
                    BoundarySlot(
                        boundary_id="B_DUM_SEAM",
                        symbol="-",
                        after_slot_index=len(stem_slots) - 1,
                        left_morph_id="M_DUM_STEM",
                        right_morph_id="M_DUM_AFFIX",
                    ),
                )
            )

        dum_form = WordForm(
            form_id="F_DUM_TMPL",
            variety_id="N00",
            concept_id="CONCEPT_000",
            cell_id="citation",
            slots=all_slots,
            boundaries=boundaries,
            morphs=all_morphs,
            tones=tuple(tones),
            syllables=(),
            etymon_id="ETY_DUM_STEM",
            lexical_stress_slot_id=stem_slots[stem_stress_local_idx].slot_id,
            lexical_stress_syllable_index=0,
        )
        dum_form = syllabify_word(
            dum_form,
            grammar=grammar,
            stress_system=eff_stress_sys,
        )
        out_form, _, _ = apply_rule_to_form(
            dum_form,
            rule,
            grammar=grammar,
            prosody_cfg=prosody_cfg,
            tone_map=eff_tone_map,
            inventory=inventory,
            branch_id="TMPL_EVOL",
            event_id="EVT_TMPL_EVOL",
            target_form_id="F_DUM_TMPL_OUT",
        )
        evolved_affix_slots = [s for s in out_form.slots if s.morph_id == "M_DUM_AFFIX"]
        evolved_segs = tuple(s.symbol for s in evolved_affix_slots)
        evolved_sids = {s.slot_id for s in evolved_affix_slots}
        has_vowel = any(get_feature_vector(s)["syllabic"] == "+" for s in evolved_segs)
        if not has_vowel:
            return evolved_segs, None, None, None
        affix_tone = next(
            (t for t in out_form.tones if t.docked_nucleus_slot_id in evolved_sids),
            None,
        )
        if affix_tone is not None:
            return (
                evolved_segs,
                affix_tone.targets,
                affix_tone.surface_chao,
                affix_tone.tone_category,
            )
        return evolved_segs, cell_tone_targets, cell_surface_chao, cell_tone_category

    def _evolve_single_template(tmpl: ParadigmTemplate) -> ParadigmTemplate:
        new_cells: list[ParadigmAffixSpec] = []
        changed_any = False
        for cell in tmpl.cells:
            if not cell.segments and not cell.post_vowel_segments:
                new_cells.append(cell)
                continue
            c_in = cell.segments
            v_in = (
                cell.post_vowel_segments
                if cell.post_vowel_segments is not None
                else cell.segments
            )
            c_segs, c_tgts, c_chao, c_cat = _run_dummy_evolution(
                c_in,
                role=cell.role,
                v_edge_stem=False,
                early_fuse=cell.early_fuse,
                cell_tone_targets=cell.tone_targets,
                cell_surface_chao=cell.surface_chao,
                cell_tone_category=cell.tone_category,
            )
            v_segs, _, _, _ = _run_dummy_evolution(
                v_in,
                role=cell.role,
                v_edge_stem=True,
                early_fuse=cell.early_fuse,
                cell_tone_targets=cell.tone_targets,
                cell_surface_chao=cell.surface_chao,
                cell_tone_category=cell.tone_category,
            )
            new_pv = v_segs if v_segs != c_segs else None
            if (
                c_segs != cell.segments
                or new_pv != cell.post_vowel_segments
                or c_tgts != cell.tone_targets
                or c_chao != cell.surface_chao
                or c_cat != cell.tone_category
            ):
                changed_any = True
                new_cells.append(
                    cell.model_copy(
                        update={
                            "segments": c_segs,
                            "post_vowel_segments": new_pv,
                            "tone_targets": c_tgts,
                            "surface_chao": c_chao,
                            "tone_category": c_cat,
                        }
                    )
                )
            else:
                new_cells.append(cell)
        if not changed_any:
            return tmpl
        return tmpl.model_copy(update={"cells": tuple(new_cells)})

    new_templates: dict[PartOfSpeech, ParadigmTemplate] = {}
    new_class_templates: dict[PartOfSpeech, tuple[ParadigmTemplate, ...]] = {}
    any_tmpl_changed = False
    for pos in templates.templates:
        orig_classes = templates.classes_for_pos(pos)
        evolved_classes = tuple(_evolve_single_template(t) for t in orig_classes)
        if evolved_classes != orig_classes:
            any_tmpl_changed = True
        new_class_templates[pos] = evolved_classes
        new_templates[pos] = evolved_classes[0]

    evolved = (
        ParadigmTemplateSet(
            profile=templates.profile,
            templates=new_templates,
            class_templates=new_class_templates,
            affix_tone_policy=templates.affix_tone_policy,
            noun_features=templates.noun_features,
            verb_features=templates.verb_features,
            retired_cells=dict(templates.retired_cells),
            gained_cell_history={
                p: dict(h) for p, h in templates.gained_cell_history.items()
            },
        )
        if any_tmpl_changed
        else templates
    )
    if live_lexemes is not None:
        evolved = sync_paradigm_templates_to_modal_live_affixes(evolved, live_lexemes)
    return evolved


def adapt_paradigm_templates_to_inventory(
    templates: ParadigmTemplateSet,
    inventory: Any,
    *,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
) -> ParadigmTemplateSet:
    """Synchronize inflectional affix segments and tones to a lineage's live ``inventory``.

    Nativizes any out-of-inventory segment in ``ParadigmAffixSpec.segments`` (and
    ``post_vowel_segments``) to the nearest live same-syllabicity segment (by articulatory
    feature distance, tie-broken lexicographically) as a fallback when an unreached phoneme
    went extinct, and updates affix tone specs when a lineage gains, drifts, or loses tone.
    """
    is_tonal = bool(getattr(inventory, "is_tonal", False))
    tone_map = dict(getattr(inventory, "tone_realization_map", {}) or {})
    policy = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
    checked_cats = tuple(getattr(inventory, "checked_tone_categories", ()) or ())
    inv_domain: ToneDomain | None = getattr(inventory, "tone_domain", None)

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
                tone_domain=inv_domain,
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
            adapted_pv: tuple[str, ...] | None = cell.post_vowel_segments
            if adapted_pv is not None and inv_set:
                adapted_pv = tuple(
                    _nativize_affix_segment_to_inventory(
                        s, inv_set, inv_cons, inv_vows, inv_all
                    )
                    for s in adapted_pv
                )
            if adapted_pv == adapted_segs:
                adapted_pv = None
            has_vowel = (
                (bool(adapted_segs) and any(get_feature_vector(s)["syllabic"] == "+" for s in adapted_segs))
                or (bool(adapted_pv) and any(get_feature_vector(s)["syllabic"] == "+" for s in adapted_pv))
            )
            if has_vowel and default_spec[1] is not None:
                t_targets, t_chao, t_cat = default_spec
            else:
                t_targets, t_chao, t_cat = None, None, None
            new_cells.append(
                cell.model_copy(
                    update={
                        "segments": adapted_segs,
                        "post_vowel_segments": adapted_pv,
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
        noun_features=templates.noun_features,
        verb_features=templates.verb_features,
        retired_cells=dict(templates.retired_cells),
        gained_cell_history={
            p: dict(h) for p, h in templates.gained_cell_history.items()
        },
    )


_STEM_MORPH_ROLES: Final[frozenset[MorphRole]] = frozenset(
    {MorphRole.ROOT, MorphRole.COMPOUND_STEM, MorphRole.REDUPLICANT}
)
_HIATUS_GLIDE_BUFFERS: Final[tuple[str, ...]] = ("j", "w", "ʔ", "h", "n")


def _pick_seam_hiatus_buffer(
    avail_c_set: Collection[str],
    left_v: str,
    right_v: str,
) -> str | None:
    """Select an in-inventory glide/glottal buffer consonant for root+affix vowel hiatus."""
    if not avail_c_set:
        return None
    lv = canonicalize_bipa_token(left_v)
    rv = canonicalize_bipa_token(right_v)
    fv_l = get_feature_vector(lv)
    fv_r = get_feature_vector(rv)
    avoid_j = (fv_l["high"] == "+" and fv_l["back"] == "-") or (
        fv_r["high"] == "+" and fv_r["back"] == "-"
    )
    avoid_w = (fv_l["high"] == "+" and fv_l["round"] == "+") or (
        fv_r["high"] == "+" and fv_r["round"] == "+"
    )
    ordered: list[str] = []
    for cand in _HIATUS_GLIDE_BUFFERS:
        if cand not in avail_c_set:
            continue
        if (cand == "j" and avoid_j) or (cand == "w" and avoid_w):
            continue
        ordered.append(cand)
    if ordered:
        return ordered[0]
    for cand in _HIATUS_GLIDE_BUFFERS:
        if cand in avail_c_set:
            return cand
    return None


def resolve_seam_hiatus(
    slots: Sequence[SegSlot],
    boundaries: Sequence[BoundarySlot],
    morphs: Sequence[Morph],
    tones: Sequence[ToneAuto],
    lexical_stress_slot_id: str | None = None,
    *,
    available_vowels: Sequence[str] | None = None,
    available_consonants: Sequence[str] | None = None,
    seam_indices: Collection[int] | None = None,
) -> tuple[
    tuple[SegSlot, ...],
    tuple[BoundarySlot, ...],
    tuple[Morph, ...],
    tuple[ToneAuto, ...],
    str | None,
    tuple[str, ...],
]:
    """Deterministically resolve identical ``V_i + V_i`` or ``VVV+`` hiatus across morph seams.

    Hard Iter-4 B4.3 invariant: **NEVER** delete a vowel slot belonging to a root/stem
    morpheme (``ROOT``, ``COMPOUND_STEM``, ``REDUPLICANT``) if doing so would leave that
    morpheme with ``< 1`` vowel! When a vowel-final root (e.g. ``sao`` or ``foa``) meets a
    single-vowel affix (``-a``), inserts an in-inventory glide/glottal buffer (``j``/``w``/``ʔ``)
    when ``available_consonants`` supplies one, or absorbs/coalesces the affix vowel while
    keeping ``>= 1`` root vowel intact.
    Preserves non-empty contiguous morphs, synchronized boundaries, tones, and lexical stress.
    """
    cur_slots = list(slots)
    cur_bounds = list(sorted(boundaries, key=lambda b: b.after_slot_index))
    cur_morphs = list(morphs)
    cur_tones = list(tones)
    cur_stress_sid = lexical_stress_slot_id
    notes: list[str] = []

    if len(cur_slots) < 2:
        return (
            tuple(cur_slots),
            tuple(cur_bounds),
            tuple(cur_morphs),
            tuple(cur_tones),
            cur_stress_sid,
            (),
        )

    avail_v_set: set[str] = set()
    if available_vowels:
        for v in available_vowels:
            cv = canonicalize_bipa_token(v)
            if get_feature_vector(cv)["syllabic"] == "+":
                avail_v_set.add(cv)

    avail_c_set: set[str] = set()
    if available_consonants:
        for c in available_consonants:
            cc = canonicalize_bipa_token(c)
            if get_feature_vector(cc)["syllabic"] == "-":
                avail_c_set.add(cc)

    active_seams: set[int] | None = set(seam_indices) if seam_indices is not None else None
    buf_seq = 0

    def _insert_buffer_at_seam(seam_i: int, buf_sym: str, *, attach_to_right: bool) -> None:
        nonlocal cur_slots, cur_bounds, active_seams, buf_seq
        ins_pos = seam_i + 1
        anchor = cur_slots[seam_i + 1] if attach_to_right else cur_slots[seam_i]
        existing_sids = {s.slot_id for s in cur_slots}
        new_sid = f"{anchor.slot_id}_hb{buf_seq}"
        while new_sid in existing_sids:
            buf_seq += 1
            new_sid = f"{anchor.slot_id}_hb{buf_seq}"
        buf_seq += 1
        buf_slot = SegSlot(
            slot_id=new_sid,
            symbol=buf_sym,
            morph_id=anchor.morph_id,
            origin_etymon_id=anchor.origin_etymon_id,
            is_borrowed=anchor.is_borrowed,
        )
        cur_slots.insert(ins_pos, buf_slot)

        rebuilt_b: list[BoundarySlot] = []
        for b in cur_bounds:
            if b.after_slot_index > seam_i:
                new_after = b.after_slot_index + 1
            elif b.after_slot_index == seam_i and not attach_to_right:
                new_after = b.after_slot_index + 1
            else:
                new_after = b.after_slot_index
            if 0 <= new_after < len(cur_slots) - 1:
                rebuilt_b.append(
                    b.model_copy(
                        update={
                            "after_slot_index": new_after,
                            "left_morph_id": cur_slots[new_after].morph_id,
                            "right_morph_id": cur_slots[new_after + 1].morph_id,
                        }
                    )
                )
        cur_bounds = rebuilt_b

        if active_seams is not None:
            shifted: set[int] = set()
            for s_idx in active_seams:
                if s_idx > seam_i:
                    ns = s_idx + 1
                elif s_idx == seam_i and not attach_to_right:
                    ns = s_idx + 1
                else:
                    ns = s_idx
                if 0 <= ns < len(cur_slots) - 1:
                    shifted.add(ns)
            active_seams = shifted

    def _delete_slot_at(drop_idx: int, keep_idx: int) -> None:
        nonlocal cur_slots, cur_bounds, cur_morphs, cur_tones, cur_stress_sid, active_seams
        dropped_sid = cur_slots[drop_idx].slot_id
        kept_sid = cur_slots[keep_idx].slot_id
        cur_slots.pop(drop_idx)

        if cur_stress_sid == dropped_sid:
            cur_stress_sid = kept_sid

        # Remap or deduplicate tones docked to dropped_sid.
        docked_sids = {
            t.docked_nucleus_slot_id
            for t in cur_tones
            if t.docked_nucleus_slot_id is not None and t.docked_nucleus_slot_id != dropped_sid
        }
        new_tones: list[ToneAuto] = []
        for t in cur_tones:
            if t.docked_nucleus_slot_id == dropped_sid:
                if kept_sid not in docked_sids:
                    new_tones.append(t.model_copy(update={"docked_nucleus_slot_id": kept_sid}))
                    docked_sids.add(kept_sid)
            else:
                new_tones.append(t)
        cur_tones = new_tones

        # Synchronize boundaries after deleting slot at drop_idx.
        by_pos: dict[int, BoundarySlot] = {}
        for b in cur_bounds:
            if b.after_slot_index < drop_idx - 1:
                new_after = b.after_slot_index
            elif b.after_slot_index == drop_idx - 1:
                new_after = drop_idx - 1
            elif b.after_slot_index == drop_idx:
                if drop_idx == 0:
                    continue
                new_after = drop_idx - 1
            else:
                new_after = b.after_slot_index - 1
            if 0 <= new_after < len(cur_slots) - 1:
                left_mid = cur_slots[new_after].morph_id
                right_mid = cur_slots[new_after + 1].morph_id
                if left_mid != right_mid:
                    existing = by_pos.get(new_after)
                    if existing is None or (b.symbol == "+" and existing.symbol != "+"):
                        by_pos[new_after] = b.model_copy(
                            update={
                                "after_slot_index": new_after,
                                "left_morph_id": left_mid,
                                "right_morph_id": right_mid,
                            }
                        )
        cur_bounds = [by_pos[pos] for pos in sorted(by_pos)]

        active_mids = {s.morph_id for s in cur_slots}
        cur_morphs = [m for m in cur_morphs if m.morph_id in active_mids]

        if active_seams is not None:
            shifted: set[int] = set()
            for s_idx in active_seams:
                if s_idx < drop_idx - 1:
                    ns = s_idx
                elif s_idx in (drop_idx - 1, drop_idx):
                    ns = drop_idx - 1
                else:
                    ns = s_idx - 1
                if 0 <= ns < len(cur_slots) - 1:
                    shifted.add(ns)
            active_seams = shifted

    for _ in range(6):
        n = len(cur_slots)
        if n < 2:
            break
        is_v = [get_feature_vector(s.symbol)["syllabic"] == "+" for s in cur_slots]
        morph_by_id = {m.morph_id: m for m in cur_morphs}
        morph_counts = Counter(s.morph_id for s in cur_slots)
        morph_vowel_counts = Counter(s.morph_id for s, v in zip(cur_slots, is_v) if v)

        def _can_drop_vowel_of(mid: str) -> bool:
            m_obj = morph_by_id.get(mid)
            if m_obj is not None and m_obj.role in _STEM_MORPH_ROLES:
                return morph_vowel_counts[mid] >= 2
            return True

        # Priority 1: Identical vowels V_i + V_i across a morph seam.
        found_ident: int | None = None
        for i in range(n - 1):
            if active_seams is not None and i not in active_seams:
                continue
            if (
                is_v[i]
                and is_v[i + 1]
                and cur_slots[i].symbol == cur_slots[i + 1].symbol
                and cur_slots[i].morph_id != cur_slots[i + 1].morph_id
            ):
                found_ident = i
                break

        if found_ident is not None:
            i = found_ident
            v_sym = cur_slots[i].symbol
            long_cand = canonicalize_bipa_token(f"{v_sym}ː")
            can_contract = (
                get_feature_vector(v_sym)["long"] == "-"
                and bool(avail_v_set)
                and long_cand != v_sym
                and long_cand in avail_v_set
            )
            left_mid = cur_slots[i].morph_id
            right_mid = cur_slots[i + 1].morph_id
            c_left = morph_counts[left_mid]
            c_right = morph_counts[right_mid]
            left_m = morph_by_id.get(left_mid)
            right_m = morph_by_id.get(right_mid)
            left_is_prefix = left_m is not None and left_m.role is MorphRole.PREFIX
            right_is_suffix = right_m is not None and right_m.role is MorphRole.SUFFIX
            can_drop_left = _can_drop_vowel_of(left_mid)
            can_drop_right = _can_drop_vowel_of(right_mid)
            buf = _pick_seam_hiatus_buffer(avail_c_set, v_sym, v_sym)

            # If this identical V_i+V_i seam is part of a VVV+ run between a stem and a single-vowel
            # affix (e.g. foa + -a) and a glide/glottal buffer is available, insert the buffer cleanly
            # inside the affix morph (foa-ja) instead of eroding the CVV root!
            in_vvv_run = (i > 0 and is_v[i - 1]) or (i + 2 < n and is_v[i + 2])
            if in_vvv_run and buf is not None:
                l_is_stem = left_m is not None and left_m.role in _STEM_MORPH_ROLES
                r_is_stem = right_m is not None and right_m.role in _STEM_MORPH_ROLES
                if (l_is_stem and not r_is_stem and c_right == 1) or (
                    r_is_stem and not l_is_stem and c_left == 1
                ):
                    _insert_buffer_at_seam(i, buf, attach_to_right=(l_is_stem and not r_is_stem))
                    notes.append(f"hiatus_epenthesis_vvv:{buf}")
                    continue

            if can_drop_left and can_drop_right:
                if left_is_prefix and c_right > 1:
                    keep_idx, drop_idx = i, i + 1
                elif c_right > 1 and (cur_slots[i + 1].slot_id != cur_stress_sid or c_left == 1):
                    keep_idx, drop_idx = i, i + 1
                elif c_left > 1:
                    keep_idx, drop_idx = i + 1, i
                elif buf is not None:
                    _insert_buffer_at_seam(i, buf, attach_to_right=not left_is_prefix)
                    notes.append(f"hiatus_epenthesis:{buf}")
                    continue
                else:
                    keep_idx, drop_idx = i, i + 1
            elif not can_drop_left and can_drop_right:
                if c_right > 1:
                    keep_idx, drop_idx = i, i + 1
                elif buf is not None:
                    _insert_buffer_at_seam(i, buf, attach_to_right=True)
                    notes.append(f"hiatus_epenthesis:{buf}")
                    continue
                else:
                    # Absorb the single-vowel suffix into the root vowel (root keeps >= 1 vowel!).
                    keep_idx, drop_idx = i, i + 1
            elif can_drop_left and not can_drop_right:
                if c_left > 1:
                    keep_idx, drop_idx = i + 1, i
                elif buf is not None:
                    _insert_buffer_at_seam(i, buf, attach_to_right=False)
                    notes.append(f"hiatus_epenthesis:{buf}")
                    continue
                else:
                    # Absorb the single-vowel prefix into the root vowel (root keeps >= 1 vowel!).
                    keep_idx, drop_idx = i + 1, i
            else:
                # Both sides are 1-vowel root/stem morphs: insert buffer if available, else stop.
                if buf is not None:
                    _insert_buffer_at_seam(i, buf, attach_to_right=not right_is_suffix)
                    notes.append(f"hiatus_epenthesis:{buf}")
                    continue
                break

            if can_contract and not (left_is_prefix and keep_idx == i):
                cur_slots[keep_idx] = cur_slots[keep_idx].model_copy(update={"symbol": long_cand})
                _delete_slot_at(drop_idx, keep_idx)
                notes.append(f"hiatus_contract:{v_sym}+{v_sym}->{long_cand}")
            else:
                _delete_slot_at(drop_idx, keep_idx)
                notes.append(f"hiatus_elide_identical:{v_sym}+{v_sym}->{v_sym}")
            continue

        # Priority 2: VVV+ (>= 3 consecutive vowels) crossing a morph seam.
        found_vvv: tuple[int, int] | None = None
        idx = 0
        while idx < n:
            if not is_v[idx]:
                idx += 1
                continue
            end = idx + 1
            while end < n and is_v[end]:
                end += 1
            if end - idx >= 3:
                seam_hits = [
                    k
                    for k in range(idx, end - 1)
                    if cur_slots[k].morph_id != cur_slots[k + 1].morph_id
                    and (active_seams is None or k in active_seams)
                ]
                if seam_hits:
                    found_vvv = (idx, end)
                    break
            idx = end

        if found_vvv is not None:
            r_start, r_end = found_vvv
            run_morph_vowels = Counter(cur_slots[k].morph_id for k in range(r_start, r_end))
            seam_positions = sorted(
                {
                    k
                    for k in range(r_start, r_end - 1)
                    if cur_slots[k].morph_id != cur_slots[k + 1].morph_id
                    and (active_seams is None or k in active_seams)
                }
            )
            # If a vowel-final/initial stem meets a single-vowel affix (e.g. sao + -a, foa + -a)
            # and an in-inventory glide/glottal buffer is available, insert the buffer cleanly
            # inside the affix morph (sao-ja, foa-ja) instead of eroding root vowels!
            buffered_vvv = False
            if avail_c_set:
                for seam_i in seam_positions:
                    l_mid = cur_slots[seam_i].morph_id
                    r_mid = cur_slots[seam_i + 1].morph_id
                    l_m = morph_by_id.get(l_mid)
                    r_m = morph_by_id.get(r_mid)
                    l_is_stem = l_m is not None and l_m.role in _STEM_MORPH_ROLES
                    r_is_stem = r_m is not None and r_m.role in _STEM_MORPH_ROLES
                    if (l_is_stem and not r_is_stem and morph_counts[r_mid] == 1) or (
                        r_is_stem and not l_is_stem and morph_counts[l_mid] == 1
                    ):
                        buf_vvv = _pick_seam_hiatus_buffer(
                            avail_c_set, cur_slots[seam_i].symbol, cur_slots[seam_i + 1].symbol
                        )
                        if buf_vvv is not None:
                            _insert_buffer_at_seam(
                                seam_i, buf_vvv, attach_to_right=(l_is_stem and not r_is_stem)
                            )
                            notes.append(f"hiatus_epenthesis_vvv:{buf_vvv}")
                            buffered_vvv = True
                            break
            if buffered_vvv:
                continue

            candidates = sorted(
                {k for s in seam_positions for k in (s, s + 1) if r_start <= k < r_end}
            )
            safe_candidates = [k for k in candidates if _can_drop_vowel_of(cur_slots[k].morph_id)]
            if not safe_candidates:
                # Never violate Minimum-1-Root-Vowel invariant; try buffer insertion else stop.
                seam_i = seam_positions[0]
                buf_fb = _pick_seam_hiatus_buffer(
                    avail_c_set, cur_slots[seam_i].symbol, cur_slots[seam_i + 1].symbol
                )
                if buf_fb is not None:
                    _insert_buffer_at_seam(seam_i, buf_fb, attach_to_right=True)
                    notes.append(f"hiatus_epenthesis_vvv:{buf_fb}")
                    continue
                break

            def _drop_priority(k: int) -> tuple[int, int, int, int, int]:
                mid = cur_slots[k].morph_id
                m_obj = morph_by_id.get(mid)
                is_prefix = m_obj is not None and m_obj.role is MorphRole.PREFIX
                leaves_morph_alive = 0 if morph_counts[mid] > 1 else 1
                more_vowels_in_run = -run_morph_vowels[mid]
                is_stressed = 1 if cur_slots[k].slot_id == cur_stress_sid else 0
                preserve_prefix = 1 if is_prefix else 0
                return (
                    leaves_morph_alive,
                    more_vowels_in_run,
                    is_stressed,
                    preserve_prefix,
                    -k,
                )

            drop_idx = min(safe_candidates, key=_drop_priority)
            keep_idx = drop_idx - 1 if drop_idx > r_start else drop_idx + 1
            dropped_sym = cur_slots[drop_idx].symbol
            _delete_slot_at(drop_idx, keep_idx)
            notes.append(f"hiatus_elide_vvv:{dropped_sym}")
            continue

        # Priority 3: Adjacent double laryngeal (h/ʔ + h/ʔ) across a morph seam.
        found_laryn: int | None = None
        for i in range(n - 1):
            if active_seams is not None and i not in active_seams:
                continue
            if (
                cur_slots[i].symbol in ("h", "ʔ")
                and cur_slots[i + 1].symbol in ("h", "ʔ")
                and cur_slots[i].morph_id != cur_slots[i + 1].morph_id
            ):
                found_laryn = i
                break

        if found_laryn is not None:
            i = found_laryn
            c_left = morph_counts[cur_slots[i].morph_id]
            c_right = morph_counts[cur_slots[i + 1].morph_id]
            left_m = morph_by_id.get(cur_slots[i].morph_id)
            left_is_prefix = left_m is not None and left_m.role is MorphRole.PREFIX
            if left_is_prefix and c_right > 1:
                keep_idx, drop_idx = i, i + 1
            elif c_right > 1:
                keep_idx, drop_idx = i, i + 1
            elif c_left > 1:
                keep_idx, drop_idx = i + 1, i
            else:
                keep_idx, drop_idx = i, i + 1
            dropped_l = cur_slots[drop_idx].symbol
            _delete_slot_at(drop_idx, keep_idx)
            notes.append(f"seam_elide_double_laryngeal:{dropped_l}")
            continue

        break

    return (
        tuple(cur_slots),
        tuple(cur_bounds),
        tuple(cur_morphs),
        tuple(cur_tones),
        cur_stress_sid,
        tuple(notes),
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


def repair_form_phonotactic_violations(
    form: WordForm,
    grammar: SyllabificationGrammar | None,
    *,
    available_vowels: Sequence[str] | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    max_passes: int = 6,
) -> WordForm:
    """Repair any ``max_onset`` / ``max_coda`` / medial-cluster violations via bounded epenthesis.

    Runs up to ``max_passes`` passes of ``find_phonotactic_violations``, preferring insertion at
    affix-side morph seams when a violating cluster spans a morph boundary, otherwise splitting
    illegal onset/coda/medial clusters with an in-inventory epenthetic vowel while keeping
    boundaries, contiguous morphs, and omnisyllabic tones strictly valid.
    """
    if grammar is None or not form.slots:
        return form
    if not find_phonotactic_violations(form.slots, form.boundaries, grammar):
        return form

    v_candidates: list[str] = []
    if available_vowels:
        for v in available_vowels:
            cv = validate_bipa_token(v, allow_chao_tone=False)
            if get_feature_vector(cv)["syllabic"] == "+" and cv not in v_candidates:
                v_candidates.append(cv)
    if not v_candidates:
        for s in form.slots:
            if get_feature_vector(s.symbol)["syllabic"] == "+" and s.symbol not in v_candidates:
                v_candidates.append(s.symbol)
    v_cand_set = set(v_candidates)
    ep_v = "a"
    for pref in ("ə", "i", "u", "e", "a"):
        if pref in v_cand_set:
            ep_v = pref
            break
    else:
        if v_candidates:
            ep_v = v_candidates[0]

    cur_slots = list(form.slots)
    cur_bounds = list(sorted(form.boundaries, key=lambda b: b.after_slot_index))
    cur_tones = list(form.tones)
    safe_fid = sanitize_id_fragment(form.form_id)
    existing_sids = {s.slot_id for s in cur_slots}
    existing_tids = {t.tone_id for t in cur_tones}

    is_omni = _is_omnisyllabic_tonal_context(
        cur_tones, cur_slots, tone_realization_map, tone_domain=tone_domain
    )
    ep_t_spec = (
        _pick_default_epenthetic_tone_spec(
            tone_realization_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=checked_tone_categories,
            existing_tones=cur_tones,
        )
        if is_omni
        else None
    )

    morph_role_by_id = {m.morph_id: m.role for m in form.morphs}
    changed = False

    for pass_idx in range(max(1, int(max_passes))):
        viols = find_phonotactic_violations(cur_slots, cur_bounds, grammar)
        if not viols:
            break
        v_entry = viols[0]
        kind = str(v_entry["kind"])
        v_idxs = [int(i) for i in v_entry["slot_indices"] if 0 <= int(i) < len(cur_slots)]
        if not v_idxs:
            break

        # Detect if violation spans a morph seam; prefer inserting inside an affix morph at the seam.
        seam_split: tuple[int, SegSlot, bool] | None = None
        for k in range(len(v_idxs) - 1):
            i_left, i_right = v_idxs[k], v_idxs[k + 1]
            if i_right == i_left + 1 and cur_slots[i_left].morph_id != cur_slots[i_right].morph_id:
                r_left = morph_role_by_id.get(cur_slots[i_left].morph_id, MorphRole.ROOT)
                r_right = morph_role_by_id.get(cur_slots[i_right].morph_id, MorphRole.ROOT)
                if r_right in (MorphRole.SUFFIX, MorphRole.PREFIX) and r_left not in (
                    MorphRole.SUFFIX,
                    MorphRole.PREFIX,
                ):
                    seam_split = (i_right, cur_slots[i_right], False)
                elif r_left in (MorphRole.SUFFIX, MorphRole.PREFIX) and r_right not in (
                    MorphRole.SUFFIX,
                    MorphRole.PREFIX,
                ):
                    seam_split = (i_right, cur_slots[i_left], True)
                else:
                    seam_split = (i_right, cur_slots[i_right], False)
                break

        if seam_split is not None:
            ins_pos, anchor, attach_left = seam_split
        else:
            if kind == "initial_geminate":
                ins_pos = v_idxs[0]
            elif kind == "onset_cluster":
                ins_pos = (v_idxs[0] + 1) if len(v_idxs) >= 2 else v_idxs[0]
            elif kind == "coda_cluster":
                ins_pos = (
                    (v_idxs[-1] + 1)
                    if grammar.max_coda == 0
                    else (v_idxs[-1] if len(v_idxs) >= 2 else v_idxs[-1] + 1)
                )
            else:
                split_off = max(
                    1, min(len(v_idxs) - 1, grammar.max_coda if grammar.max_coda > 0 else 1)
                )
                ins_pos = v_idxs[split_off] if len(v_idxs) >= 2 else (v_idxs[0] + 1)
            ins_pos = max(0, min(len(cur_slots), ins_pos))
            if ins_pos > 0:
                anchor = cur_slots[ins_pos - 1]
                attach_left = True
            else:
                anchor = cur_slots[ins_pos]
                attach_left = False

        sid = f"S_{safe_fid}_phrep_{pass_idx}"
        while sid in existing_sids:
            sid = f"{sid}_x"
        existing_sids.add(sid)
        cur_slots.insert(
            ins_pos,
            SegSlot(
                slot_id=sid,
                symbol=ep_v,
                morph_id=anchor.morph_id,
                origin_etymon_id=anchor.origin_etymon_id,
                is_borrowed=anchor.is_borrowed,
            ),
        )
        shifted_b: list[BoundarySlot] = []
        for b in cur_bounds:
            if b.after_slot_index > ins_pos - 1:
                new_after = b.after_slot_index + 1
            elif b.after_slot_index == ins_pos - 1 and attach_left:
                new_after = b.after_slot_index + 1
            else:
                new_after = b.after_slot_index
            if 0 <= new_after < len(cur_slots) - 1:
                shifted_b.append(
                    b.model_copy(
                        update={
                            "after_slot_index": new_after,
                            "left_morph_id": cur_slots[new_after].morph_id,
                            "right_morph_id": cur_slots[new_after + 1].morph_id,
                        }
                    )
                )
        cur_bounds = shifted_b
        if ep_t_spec is not None:
            ep_tgts, ep_chao, ep_cat = ep_t_spec
            ep_tid = f"T_{safe_fid}_phrep_{pass_idx}"
            while ep_tid in existing_tids:
                ep_tid = f"{ep_tid}_x"
            existing_tids.add(ep_tid)
            cur_tones.append(
                ToneAuto(
                    tone_id=ep_tid,
                    targets=ep_tgts,
                    docked_nucleus_slot_id=sid,
                    surface_chao=ep_chao,
                    tone_category=ep_cat,
                )
            )
        changed = True

    if not changed:
        return form

    slot_order = {s.slot_id: idx for idx, s in enumerate(cur_slots)}
    cur_tones.sort(
        key=lambda t: (
            slot_order.get(t.docked_nucleus_slot_id, len(cur_slots))
            if t.docked_nucleus_slot_id is not None
            else len(cur_slots) + 1
        )
    )
    repaired = form.model_copy(
        update={
            "slots": tuple(cur_slots),
            "boundaries": tuple(cur_bounds),
            "tones": tuple(cur_tones),
            "syllables": (),
        }
    )
    if syllabify_fn is not None:
        return syllabify_fn(repaired)
    return syllabify_word(repaired, grammar=grammar)


def _inflect_single_cell_spec(
    stem_form: WordForm,
    cell_spec: ParadigmAffixSpec,
    *,
    target_variety: str,
    target_concept: str,
    base_prefix: str,
    available_vowels: Sequence[str] | None = None,
    eff_policy: AffixTonePolicy | None = None,
    eff_tone_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    eff_checked: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> ParadigmCell:
    """Inflect ``stem_form`` for a single ``ParadigmAffixSpec`` cell."""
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

    active_affix_segments: tuple[str, ...] = cell_spec.segments
    if active_affix_segments and any(
        m.role is cell_spec.role
        and (m.etymon_id == cell_spec.etymon_id or m.gloss == cell_spec.cell_id)
        for m in cloned_morphs
    ):
        # Never double-stack the identical inflectional affix onto a stem already carrying it.
        active_affix_segments = ()
    if active_affix_segments and cell_spec.post_vowel_segments is not None and cloned_stem_slots:
        edge_slot = (
            cloned_stem_slots[0]
            if cell_spec.role is MorphRole.PREFIX
            else cloned_stem_slots[-1]
        )
        if get_feature_vector(edge_slot.symbol)["syllabic"] == "+":
            active_affix_segments = cell_spec.post_vowel_segments

    if active_affix_segments:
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
        for a_idx, seg in enumerate(active_affix_segments):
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
                        tone_domain=tone_domain,
                    )
                elif cell_spec.surface_chao is not None and cell_spec.tone_targets is not None:
                    if not _is_privative_tone_system_par(eff_tone_map, tone_domain):
                        t_targets = cell_spec.tone_targets
                        t_chao = cell_spec.surface_chao
                        t_cat = cell_spec.tone_category
                elif eff_policy is AffixTonePolicy.DEFAULT_LOW and eff_tone_map:
                    t_targets, t_chao, t_cat = resolve_policy_affix_tone(
                        affix_policy=AffixTonePolicy.DEFAULT_LOW,
                        tone_realization_map=eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        checked_tone_categories=eff_checked,
                        tone_domain=tone_domain,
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

    if active_affix_segments and grammar is not None:
        before_viols = find_phonotactic_violations(cloned_stem_slots, cloned_boundaries, grammar)
        after_viols = find_phonotactic_violations(all_slots, all_boundaries, grammar)
        if len(after_viols) > len(before_viols):
            # Insert minimal linking vowel(s) inside the affix morph at violating seams in a bounded loop
            # (M4: re-check after each insertion so multi-seam cells cannot retain a residual violation).
            ep_v = "a"
            if available_vowels:
                v_avail = [validate_bipa_token(v, allow_chao_tone=False) for v in available_vowels]
                v_set = set(v_avail)
                for pref in ("ə", "i", "u", "e", "a"):
                    if pref in v_set:
                        ep_v = pref
                        break
                else:
                    if v_avail:
                        ep_v = v_avail[0]
            affix_mid_seam = f"M_{cell_form_id}_affix"
            existing_sids = {s.slot_id for s in all_slots}
            for pass_idx in range(3):
                cur_viols = find_phonotactic_violations(all_slots, all_boundaries, grammar)
                if len(cur_viols) <= len(before_viols):
                    break
                target_v = next(
                    (
                        v
                        for v in cur_viols
                        if any(
                            0 <= i < len(all_slots) and all_slots[i].morph_id == affix_mid_seam
                            for i in v["slot_indices"]
                        )
                    ),
                    None,
                )
                if target_v is None:
                    break
                v_idxs = [int(i) for i in target_v["slot_indices"]]
                aff_idxs = [i for i in v_idxs if all_slots[i].morph_id == affix_mid_seam]
                stem_idxs = [i for i in v_idxs if all_slots[i].morph_id != affix_mid_seam]
                if not aff_idxs:
                    break
                if stem_idxs:
                    # Cluster spans the stem-affix seam: insert linking vowel at the affix side of the seam.
                    if cell_spec.role is MorphRole.PREFIX:
                        ins_idx = aff_idxs[-1] + 1
                        shift_thresh = ins_idx - 1
                    else:
                        ins_idx = aff_idxs[0]
                        shift_thresh = ins_idx
                elif len(aff_idxs) >= 2:
                    # Violating cluster lies entirely inside the affix morph: split inside the affix cluster.
                    ins_idx = aff_idxs[0] + 1
                    shift_thresh = ins_idx
                else:
                    # Single affix coda consonant violating max_coda=0: epenthesize vowel after it.
                    ins_idx = aff_idxs[-1] + 1
                    shift_thresh = ins_idx - 1 if cell_spec.role is MorphRole.PREFIX else ins_idx
                sid = f"S_{cell_form_id}_affix_link_{pass_idx}"
                while sid in existing_sids:
                    sid = f"{sid}_x"
                existing_sids.add(sid)
                link_slot = SegSlot(
                    slot_id=sid,
                    symbol=ep_v,
                    morph_id=affix_mid_seam,
                    origin_etymon_id=cell_spec.etymon_id,
                    is_borrowed=False,
                )
                all_slots.insert(ins_idx, link_slot)
                if _is_omnisyllabic_tonal_context(
                    all_tones, cloned_stem_slots, eff_tone_map, tone_domain=tone_domain
                ):
                    ep_t_spec = _pick_default_epenthetic_tone_spec(
                        eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        checked_tone_categories=eff_checked,
                        existing_tones=all_tones,
                    )
                    if ep_t_spec is not None:
                        ep_tgts, ep_chao, ep_cat = ep_t_spec
                        existing_tids = {t.tone_id for t in all_tones}
                        ep_tid = f"T_{cell_form_id}_link_{pass_idx}"
                        while ep_tid in existing_tids:
                            ep_tid = f"{ep_tid}_x"
                        all_tones.append(
                            ToneAuto(
                                tone_id=ep_tid,
                                targets=ep_tgts,
                                docked_nucleus_slot_id=sid,
                                surface_chao=ep_chao,
                                tone_category=ep_cat,
                            )
                        )
                all_boundaries = [
                    b.model_copy(
                        update={
                            "after_slot_index": b.after_slot_index
                            + (1 if b.after_slot_index >= shift_thresh else 0)
                        }
                    )
                    for b in all_boundaries
                ]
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

    remapped_stress_sid = (
        slot_id_map.get(stem_form.lexical_stress_slot_id)
        if stem_form.lexical_stress_slot_id is not None
        else None
    )
    if active_affix_segments:
        affix_mid_hiatus = f"M_{cell_form_id}_affix"
        affix_seams = {
            idx
            for idx in range(len(all_slots) - 1)
            if (all_slots[idx].morph_id == affix_mid_hiatus)
            != (all_slots[idx + 1].morph_id == affix_mid_hiatus)
        }
        if affix_seams:
            (
                res_slots,
                res_bounds,
                res_morphs,
                res_tones,
                remapped_stress_sid,
                _,
            ) = resolve_seam_hiatus(
                all_slots,
                all_boundaries,
                all_morphs,
                all_tones,
                remapped_stress_sid,
                available_vowels=available_vowels,
                seam_indices=affix_seams,
            )
            all_slots = list(res_slots)
            all_boundaries = list(res_bounds)
            all_morphs = list(res_morphs)
            all_tones = list(res_tones)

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
        noise_channels=stem_form.noise_channels,
        lexical_stress_slot_id=remapped_stress_sid,
        lexical_stress_syllable_index=stem_form.lexical_stress_syllable_index,
    )
    if grammar is not None and find_phonotactic_violations(
        cell_form.slots, cell_form.boundaries, grammar
    ):
        # Iter-3 RC4: repair residual seam or stem coda/onset violations unconditionally
        # (even when the incoming stem already carried a violation, e.g. joml + -nu -> jomlənu).
        cell_form = repair_form_phonotactic_violations(
            cell_form,
            grammar,
            available_vowels=available_vowels,
            tone_realization_map=eff_tone_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=eff_checked,
            tone_domain=tone_domain,
            syllabify_fn=syllabify_fn,
        )
    elif syllabify_fn is not None:
        cell_form = syllabify_fn(cell_form)

    # Iter-14 SP-2: An early-fused affix (early_fuse=True, no overt '-' boundary) forms a
    # single surface phonological word with the stem; in equipollent tonal systems every
    # early-fused affix syllable must carry a valid declared tone (respecting checked vs smooth).
    if (
        active_affix_segments
        and cell_spec.early_fuse
        and eff_tone_map
        and is_equipollent_syllable_tone_system(tone_domain, eff_tone_map)
    ):
        syl_ef = cell_form if cell_form.syllables else syllabify_word(cell_form, grammar=grammar)
        slot_by_id_ef = {s.slot_id: s for s in syl_ef.slots}
        docked_ef = {
            t.docked_nucleus_slot_id
            for t in syl_ef.tones
            if t.docked_nucleus_slot_id is not None and t.surface_chao is not None
        }
        affix_mid_ef = f"M_{cell_form_id}_affix"
        checked_set_ef = set(eff_checked) | {
            c for c in eff_tone_map if c == "D" or (c.startswith("D") and len(c) >= 2 and c[1:].isdigit())
        }
        checked_pool_ef = [
            (cat, chao)
            for cat, chao in sorted(eff_tone_map.items())
            if cat in checked_set_ef and is_chao_tone_token(chao)
        ]
        ef_tones = list(cell_form.tones)
        used_tids_ef = {t.tone_id for t in ef_tones}
        added_ef = False
        for syl_i_ef, syl in enumerate(syl_ef.syllables):
            if not syl.nucleus_slot_ids:
                continue
            nuc_id = syl.nucleus_slot_ids[0]
            if nuc_id in docked_ef:
                continue
            if slot_by_id_ef[nuc_id].morph_id != affix_mid_ef:
                continue
            syl_chk = is_checked_syllable(syl, slot_by_id_ef)
            if syl_chk and checked_pool_ef:
                ef_cat, ef_chao = min(
                    checked_pool_ef,
                    key=lambda item: (
                        max(parse_chao_tone(item[1])) - min(parse_chao_tone(item[1])),
                        abs((sum(parse_chao_tone(item[1])) / float(len(parse_chao_tone(item[1])))) - 3.0),
                        item[0],
                    ),
                )
                ef_tgts = (
                    tone_targets_map[ef_cat]
                    if (tone_targets_map is not None and ef_cat in tone_targets_map)
                    else chao_to_targets(ef_chao)
                )
            else:
                ef_spec = _pick_default_epenthetic_tone_spec(
                    eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    checked_tone_categories=eff_checked,
                    existing_tones=ef_tones,
                )
                if ef_spec is None:
                    continue
                ef_tgts, ef_chao, ef_cat = ef_spec
            ef_tid = f"T_{cell_form_id}_ef_{syl_i_ef}"
            while ef_tid in used_tids_ef:
                ef_tid = f"{ef_tid}_x"
            used_tids_ef.add(ef_tid)
            ef_tones.append(
                ToneAuto(
                    tone_id=ef_tid,
                    targets=ef_tgts,
                    docked_nucleus_slot_id=nuc_id,
                    surface_chao=ef_chao,
                    tone_category=ef_cat,
                )
            )
            docked_ef.add(nuc_id)
            added_ef = True
        if added_ef:
            slot_ord_ef = {s.slot_id: idx for idx, s in enumerate(cell_form.slots)}
            ef_tones.sort(
                key=lambda t: (
                    slot_ord_ef.get(t.docked_nucleus_slot_id, len(cell_form.slots))
                    if t.docked_nucleus_slot_id is not None
                    else len(cell_form.slots) + 1
                )
            )
            cell_form = cell_form.model_copy(update={"tones": tuple(ef_tones), "syllables": ()})
            if syllabify_fn is not None:
                cell_form = syllabify_fn(cell_form)
            elif grammar is not None:
                cell_form = syllabify_word(cell_form, grammar=grammar)

    return ParadigmCell(
        cell_id=cell_spec.cell_id,
        features=cell_spec.features,
        is_citation=cell_spec.is_citation,
        form=cell_form,
    )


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
    tone_domain: ToneDomain | None = None,
    inventory: Any | None = None,
    grammar: SyllabificationGrammar | None = None,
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
    eff_domain = tone_domain
    if eff_domain is None and inventory is not None:
        eff_domain = getattr(inventory, "tone_domain", None)

    cells = [
        _inflect_single_cell_spec(
            stem_form,
            cell_spec,
            target_variety=target_variety,
            target_concept=target_concept,
            base_prefix=base_prefix,
            available_vowels=available_vowels,
            eff_policy=eff_policy,
            eff_tone_map=eff_tone_map,
            tone_targets_map=tone_targets_map,
            eff_checked=eff_checked,
            tone_domain=eff_domain,
            grammar=grammar,
            syllabify_fn=syllabify_fn,
        )
        for cell_spec in template.cells
    ]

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
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    citation_only_latent_pool: bool = False,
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
    eff_domain = (
        getattr(inventory, "tone_domain", None)
        if inventory is not None
        else getattr(proto_lexicon, "tone_domain", None)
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
        grammar=grammar,
    )
    concept_profiles = proto_lexicon.concept_profiles_by_id()
    target_variety = validate_safe_identifier(proto_lexicon.variety_id, field_name="variety_id")
    var_frag = sanitize_id_fragment(target_variety)

    def _inflect_map(
        entries: Mapping[str, LexemeEntry],
        *,
        citation_only: bool = False,
    ) -> dict[str, LexemeEntry]:
        class_map = _assign_inflectional_classes(entries, templates, concept_profiles, rng)
        updated: dict[str, LexemeEntry] = {}
        for cid, entry in entries.items():
            stem_form = entry.citation_forms[0]
            tmpl = class_map.get(cid, templates.for_pos(entry.pos))
            if citation_only:
                cit_spec = next(c for c in tmpl.cells if c.cell_id == tmpl.citation_cell_id)
                base_prefix = f"F_{var_frag}_{sanitize_id_fragment(cid)}"
                cit_cell = _inflect_single_cell_spec(
                    stem_form,
                    cit_spec,
                    target_variety=target_variety,
                    target_concept=validate_safe_identifier(cid, field_name="concept_id"),
                    base_prefix=base_prefix,
                    available_vowels=vowels,
                    eff_policy=eff_policy,
                    eff_tone_map=eff_tone_map,
                    tone_targets_map=eff_targets_map,
                    eff_checked=eff_checked,
                    tone_domain=eff_domain,
                    grammar=grammar,
                    syllabify_fn=syllabify_fn,
                )
                updated[cid] = entry.model_copy(
                    update={
                        "citation_forms": (cit_cell.form,),
                        "paradigm": None,
                    }
                )
                continue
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
                tone_domain=eff_domain,
                grammar=grammar,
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

    new_core = _inflect_map(proto_lexicon.core_lexicon, citation_only=False)
    new_pool = _inflect_map(proto_lexicon.latent_pool, citation_only=citation_only_latent_pool)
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
    grammar: SyllabificationGrammar | None = None,
    available_vowels: Sequence[str] | None = None,
    available_consonants: Sequence[str] | None = None,
    cell_spec: ParadigmAffixSpec | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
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

    old_span_vowels = [
        old_slot.slot_id
        for old_slot in old_span_slots
        if get_feature_vector(old_slot.symbol)["syllabic"] == "+"
    ]

    def _resolve_leveled_stem_stress_sid(old_stress_sid: str | None) -> str | None:
        if not new_span_vowels:
            return None
        # Iter-18 SP-18.2:
        # (a) If model_form's stressed slot matches a paired model_sid in new_span_vowels, use its new_sid.
        if model_form is not None and model_form.lexical_stress_slot_id is not None:
            model_stress_sid = model_form.lexical_stress_slot_id
            for new_sid, model_sid in new_span_vowels:
                if model_sid == model_stress_sid:
                    return new_sid
        # (b) Otherwise preserve target's ordinal stressed vowel position within the replaced stem span.
        if old_stress_sid is not None and old_stress_sid in old_span_vowels:
            k = old_span_vowels.index(old_stress_sid)
            return new_span_vowels[min(k, len(new_span_vowels) - 1)][0]
        # (c) Fallback to stem vowel 0.
        return new_span_vowels[0][0]

    rebuilt_lex_stress_sid = target_form.lexical_stress_slot_id
    if rebuilt_lex_stress_sid is not None and rebuilt_lex_stress_sid not in surviving_slot_ids:
        rebuilt_lex_stress_sid = _resolve_leveled_stem_stress_sid(
            target_form.lexical_stress_slot_id
        )

    merged_noise_channels = tuple(
        dict.fromkeys(
            (
                *target_form.noise_channels,
                *(model_form.noise_channels if model_form is not None else ()),
            )
        )
    )
    rebuilt_morphs: list[Morph] = list(target_form.morphs)

    # Iter-4 B4.3 (FAM_05 Med #6): When leveling copies a vowel-final/initial stem onto a cell
    # whose template carries post_vowel_segments allomorphy (-im/-m, -it/-t), select the matching
    # allomorph cleanly before seam hiatus & cluster repair!
    if cell_spec is not None and cell_spec.post_vowel_segments is not None and cell_spec.segments:
        aff_morph = next(
            (
                m
                for m in rebuilt_morphs
                if not m.lexicalized
                and m.morph_id != target_morph_id
                and m.role is cell_spec.role
                and (m.etymon_id == cell_spec.etymon_id or m.gloss == cell_spec.cell_id)
            ),
            None,
        )
        if aff_morph is not None:
            aff_indices = [i for i, s in enumerate(rebuilt_slots) if s.morph_id == aff_morph.morph_id]
            if aff_indices and aff_indices == list(range(aff_indices[0], aff_indices[-1] + 1)):
                a_start = aff_indices[0]
                a_end = aff_indices[-1] + 1
                stem_edge = (
                    rebuilt_slots[a_start - 1]
                    if (cell_spec.role is MorphRole.SUFFIX and a_start > 0)
                    else (
                        rebuilt_slots[a_end]
                        if (cell_spec.role is MorphRole.PREFIX and a_end < len(rebuilt_slots))
                        else None
                    )
                )
                if stem_edge is not None:
                    is_v_edge = get_feature_vector(stem_edge.symbol)["syllabic"] == "+"
                    desired_aff = (
                        cell_spec.post_vowel_segments if is_v_edge else cell_spec.segments
                    )
                    cur_aff_syms = tuple(s.symbol for s in rebuilt_slots[a_start:a_end])
                    if cur_aff_syms != desired_aff and cur_aff_syms in (
                        cell_spec.segments,
                        cell_spec.post_vowel_segments,
                    ):
                        old_aff_slots = rebuilt_slots[a_start:a_end]
                        old_aff_sids = {s.slot_id for s in old_aff_slots}
                        existing_sids_a = {s.slot_id for s in rebuilt_slots}
                        new_aff_slots: list[SegSlot] = []
                        for a_i, seg_sym in enumerate(desired_aff):
                            a_sid = f"S_{safe_fid}_allo_{a_i}"
                            while a_sid in existing_sids_a:
                                a_sid = f"{a_sid}_x"
                            existing_sids_a.add(a_sid)
                            new_aff_slots.append(
                                SegSlot(
                                    slot_id=a_sid,
                                    symbol=seg_sym,
                                    morph_id=aff_morph.morph_id,
                                    origin_etymon_id=cell_spec.etymon_id,
                                    is_borrowed=old_aff_slots[0].is_borrowed,
                                )
                            )
                        delta_aff = len(new_aff_slots) - len(old_aff_slots)
                        rebuilt_slots = (
                            rebuilt_slots[:a_start] + new_aff_slots + rebuilt_slots[a_end:]
                        )
                        shifted_ab: list[BoundarySlot] = []
                        seen_ab: set[int] = set()
                        for b in rebuilt_boundaries:
                            if b.after_slot_index < a_start:
                                na = b.after_slot_index
                            elif b.after_slot_index >= a_end - 1:
                                na = b.after_slot_index + delta_aff
                            else:
                                continue
                            if 0 <= na < len(rebuilt_slots) - 1 and na not in seen_ab:
                                seen_ab.add(na)
                                shifted_ab.append(
                                    b.model_copy(
                                        update={
                                            "after_slot_index": na,
                                            "left_morph_id": rebuilt_slots[na].morph_id,
                                            "right_morph_id": rebuilt_slots[na + 1].morph_id,
                                        }
                                    )
                                )
                        rebuilt_boundaries = shifted_ab
                        old_aff_tones = [
                            t for t in rebuilt_tones if t.docked_nucleus_slot_id in old_aff_sids
                        ]
                        kept_tones_a = [
                            t for t in rebuilt_tones if t.docked_nucleus_slot_id not in old_aff_sids
                        ]
                        new_aff_vowels = [
                            s for s in new_aff_slots if get_feature_vector(s.symbol)["syllabic"] == "+"
                        ]
                        used_tids_a = {t.tone_id for t in kept_tones_a}
                        for av_i, av_slot in enumerate(new_aff_vowels):
                            src_at = (
                                old_aff_tones[av_i]
                                if av_i < len(old_aff_tones)
                                else (old_aff_tones[-1] if old_aff_tones else None)
                            )
                            if src_at is None and _is_omnisyllabic_tonal_context(
                                kept_tones_a, rebuilt_slots, tone_realization_map, tone_domain=tone_domain
                            ):
                                ep_spec_a = _pick_default_epenthetic_tone_spec(
                                    tone_realization_map,
                                    tone_targets_map=tone_targets_map,
                                    checked_tone_categories=checked_tone_categories,
                                    existing_tones=kept_tones_a,
                                )
                                if ep_spec_a is not None:
                                    a_tid = f"T_{safe_fid}_allo_{av_i}"
                                    while a_tid in used_tids_a:
                                        a_tid = f"{a_tid}_x"
                                    used_tids_a.add(a_tid)
                                    kept_tones_a.append(
                                        ToneAuto(
                                            tone_id=a_tid,
                                            targets=ep_spec_a[0],
                                            docked_nucleus_slot_id=av_slot.slot_id,
                                            surface_chao=ep_spec_a[1],
                                            tone_category=ep_spec_a[2],
                                        )
                                    )
                            elif src_at is not None:
                                a_tid = f"T_{safe_fid}_allo_{av_i}"
                                while a_tid in used_tids_a:
                                    a_tid = f"{a_tid}_x"
                                used_tids_a.add(a_tid)
                                kept_tones_a.append(
                                    src_at.model_copy(
                                        update={"tone_id": a_tid, "docked_nucleus_slot_id": av_slot.slot_id}
                                    )
                                )
                        rebuilt_tones = kept_tones_a
                        if rebuilt_lex_stress_sid in old_aff_sids:
                            rebuilt_lex_stress_sid = (
                                new_aff_vowels[0].slot_id
                                if new_aff_vowels
                                else _resolve_leveled_stem_stress_sid(
                                    target_form.lexical_stress_slot_id
                                )
                            )

    # Resolve any V_i+V_i or VVV+ hiatus created at the leveled stem seam (preserving >= 1 root vowel).
    lvl_seams = {
        idx
        for idx in range(len(rebuilt_slots) - 1)
        if (rebuilt_slots[idx].morph_id == target_morph_id)
        != (rebuilt_slots[idx + 1].morph_id == target_morph_id)
    }
    if lvl_seams:
        (
            hs_slots,
            hs_bounds,
            hs_morphs,
            hs_tones,
            rebuilt_lex_stress_sid,
            _,
        ) = resolve_seam_hiatus(
            rebuilt_slots,
            rebuilt_boundaries,
            rebuilt_morphs,
            rebuilt_tones,
            rebuilt_lex_stress_sid,
            available_vowels=available_vowels,
            available_consonants=available_consonants,
            seam_indices=lvl_seams,
        )
        rebuilt_slots = list(hs_slots)
        rebuilt_boundaries = list(hs_bounds)
        rebuilt_morphs = list(hs_morphs)
        rebuilt_tones = list(hs_tones)

    # 3-pass phonotactic seam/linking-vowel repair after analogical stem replacement
    # so leveling NEVER leaves illegal stem+affix codas/clusters like -kl#, -km#, -hl#.
    if grammar is not None and find_phonotactic_violations(rebuilt_slots, rebuilt_boundaries, grammar):
        ep_v = "a"
        v_candidates: list[str] = []
        if available_vowels:
            for v in available_vowels:
                cv = validate_bipa_token(v, allow_chao_tone=False)
                if get_feature_vector(cv)["syllabic"] == "+" and cv not in v_candidates:
                    v_candidates.append(cv)
        if not v_candidates:
            for s in rebuilt_slots:
                if get_feature_vector(s.symbol)["syllabic"] == "+" and s.symbol not in v_candidates:
                    v_candidates.append(s.symbol)
        v_cand_set = set(v_candidates)
        for pref in ("ə", "i", "u", "e", "a"):
            if pref in v_cand_set:
                ep_v = pref
                break
        else:
            if v_candidates:
                ep_v = v_candidates[0]
        is_omni_tonal = _is_omnisyllabic_tonal_context(
            rebuilt_tones, rebuilt_slots, tone_realization_map, tone_domain=tone_domain
        )
        ep_t_spec = (
            _pick_default_epenthetic_tone_spec(
                tone_realization_map,
                tone_targets_map=tone_targets_map,
                checked_tone_categories=checked_tone_categories,
                existing_tones=rebuilt_tones,
            )
            if is_omni_tonal
            else None
        )
        existing_sids_r = {s.slot_id for s in rebuilt_slots}
        existing_tids_r = {t.tone_id for t in rebuilt_tones}
        for pass_idx in range(6):
            viols = find_phonotactic_violations(rebuilt_slots, rebuilt_boundaries, grammar)
            if not viols:
                break
            v_entry = viols[0]
            kind = str(v_entry["kind"])
            v_idxs = [int(i) for i in v_entry["slot_indices"]]
            if not v_idxs:
                break
            non_target_idxs = [
                i for i in v_idxs if 0 <= i < len(rebuilt_slots) and rebuilt_slots[i].morph_id != target_morph_id
            ]
            target_idxs = [
                i for i in v_idxs if 0 <= i < len(rebuilt_slots) and rebuilt_slots[i].morph_id == target_morph_id
            ]
            if non_target_idxs and target_idxs:
                # Violation spans the stem-affix seam: insert linking vowel inside the affix morph at the seam.
                if non_target_idxs[0] > target_idxs[-1]:
                    ins_pos = non_target_idxs[0]
                    anchor = rebuilt_slots[non_target_idxs[0]]
                    attach_left = False
                else:
                    ins_pos = non_target_idxs[-1] + 1
                    anchor = rebuilt_slots[non_target_idxs[-1]]
                    attach_left = True
            else:
                if kind == "onset_cluster":
                    ins_pos = (v_idxs[0] + 1) if len(v_idxs) >= 2 else v_idxs[0]
                elif kind == "coda_cluster":
                    ins_pos = (
                        (v_idxs[-1] + 1)
                        if grammar.max_coda == 0
                        else (v_idxs[-1] if len(v_idxs) >= 2 else v_idxs[-1] + 1)
                    )
                else:
                    split_off = max(1, min(len(v_idxs) - 1, grammar.max_coda if grammar.max_coda > 0 else 1))
                    ins_pos = v_idxs[split_off] if len(v_idxs) >= 2 else (v_idxs[0] + 1)
                ins_pos = max(0, min(len(rebuilt_slots), ins_pos))
                if ins_pos > 0:
                    anchor = rebuilt_slots[ins_pos - 1]
                    attach_left = True
                else:
                    anchor = rebuilt_slots[ins_pos]
                    attach_left = False

            sid = f"S_{safe_fid}_lvllink_{pass_idx}"
            while sid in existing_sids_r:
                sid = f"{sid}_x"
            existing_sids_r.add(sid)
            rebuilt_slots.insert(
                ins_pos,
                SegSlot(
                    slot_id=sid,
                    symbol=ep_v,
                    morph_id=anchor.morph_id,
                    origin_etymon_id=anchor.origin_etymon_id,
                    is_borrowed=anchor.is_borrowed,
                ),
            )
            shifted_b: list[BoundarySlot] = []
            for b in rebuilt_boundaries:
                if b.after_slot_index > ins_pos - 1:
                    new_after = b.after_slot_index + 1
                elif b.after_slot_index == ins_pos - 1 and attach_left:
                    new_after = b.after_slot_index + 1
                else:
                    new_after = b.after_slot_index
                if 0 <= new_after < len(rebuilt_slots) - 1:
                    shifted_b.append(
                        b.model_copy(
                            update={
                                "after_slot_index": new_after,
                                "left_morph_id": rebuilt_slots[new_after].morph_id,
                                "right_morph_id": rebuilt_slots[new_after + 1].morph_id,
                            }
                        )
                    )
            rebuilt_boundaries = shifted_b
            if ep_t_spec is not None:
                ep_tgts, ep_chao, ep_cat = ep_t_spec
                ep_tid = f"T_{safe_fid}_lvllink_{pass_idx}"
                while ep_tid in existing_tids_r:
                    ep_tid = f"{ep_tid}_x"
                existing_tids_r.add(ep_tid)
                rebuilt_tones.append(
                    ToneAuto(
                        tone_id=ep_tid,
                        targets=ep_tgts,
                        docked_nucleus_slot_id=sid,
                        surface_chao=ep_chao,
                        tone_category=ep_cat,
                    )
                )
        slot_order = {s.slot_id: idx for idx, s in enumerate(rebuilt_slots)}
        rebuilt_tones = sorted(
            rebuilt_tones,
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
        morphs=tuple(rebuilt_morphs),
        tones=tuple(rebuilt_tones),
        syllables=(),
        etymon_id=target_form.etymon_id,
        is_loan=target_form.is_loan,
        loan_event_id=target_form.loan_event_id,
        has_noise=target_form.has_noise or (model_form is not None and model_form.has_noise),
        noise_channels=merged_noise_channels,
        lexical_stress_slot_id=rebuilt_lex_stress_sid,
        lexical_stress_syllable_index=target_form.lexical_stress_syllable_index,
    )
    if syllabify_fn is not None:
        rebuilt = syllabify_fn(rebuilt)
    else:
        rebuilt = syllabify_word(rebuilt, grammar=grammar)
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
    # Identify any inflectional morph unique to the citation cell (not shared across other paradigm cells).
    other_cell_etymons: set[str] = set()
    has_other_cells = False
    for c in paradigm.cells:
        if c.cell_id != cit_cell.cell_id:
            has_other_cells = True
            for m in c.form.morphs:
                other_cell_etymons.add(m.etymon_id)

    strip_morph_ids = {
        m.morph_id
        for m in cit_form.morphs
        if m.role in (MorphRole.PREFIX, MorphRole.SUFFIX)
        and (
            (
                not m.lexicalized
                and (
                    m.etymon_id in inflectional_etymons
                    or m.etymon_id.startswith("ETY_AFFIX_")
                    or m.gloss == cit_cell.cell_id
                    or (m.gloss is not None and m.gloss in _ALL_INFLECTIONAL_CELL_IDS)
                )
            )
            or (
                # Even if boundary fusion marked a single cell's inflectional affix lexicalized=True,
                # strip it when extracting the shared paradigm stem if other cells of the same
                # multi-cell paradigm do not share that inflectional morph (prevents -ne-ne-ne!).
                has_other_cells
                and (
                    m.gloss == cit_cell.cell_id
                    or m.etymon_id in inflectional_etymons
                    or m.etymon_id.startswith("ETY_AFFIX_")
                )
                and m.etymon_id not in other_cell_etymons
            )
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

    # Iter-14 SP-2d: When stripping an inner morph between two kept spans drops both flanking
    # boundaries, emit one replacement boundary at the newly adjacent seam (strongest symbol: '+' > '-').
    used_bids: set[str] = {b.boundary_id for b in stem_boundaries}
    for new_i in range(len(kept_indexed_slots) - 1):
        if new_i in seen_bpos:
            continue
        orig_left, left_slot = kept_indexed_slots[new_i]
        orig_right, right_slot = kept_indexed_slots[new_i + 1]
        if left_slot.morph_id == right_slot.morph_id:
            continue
        dropped_between = [
            b
            for b in cit_form.boundaries
            if orig_left <= b.after_slot_index < orig_right
        ]
        if not dropped_between:
            continue
        rep_symbol: Literal["+", "-"] = (
            "+" if any(b.symbol == "+" for b in dropped_between) else "-"
        )
        rep_bid = dropped_between[0].boundary_id
        if rep_bid in used_bids:
            suffix_n = 1
            while f"{rep_bid}_r{suffix_n}" in used_bids:
                suffix_n += 1
            rep_bid = f"{rep_bid}_r{suffix_n}"
        used_bids.add(rep_bid)
        seen_bpos.add(new_i)
        stem_boundaries.append(
            BoundarySlot(
                boundary_id=rep_bid,
                symbol=rep_symbol,
                after_slot_index=new_i,
                left_morph_id=left_slot.morph_id,
                right_morph_id=right_slot.morph_id,
            )
        )
    stem_boundaries.sort(key=lambda item: item.after_slot_index)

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
        noise_channels=cit_form.noise_channels,
        lexical_stress_slot_id=(
            cit_form.lexical_stress_slot_id
            if cit_form.lexical_stress_slot_id in stem_slot_ids
            else None
        ),
        lexical_stress_syllable_index=cit_form.lexical_stress_syllable_index,
    )


def compute_cell_count_analogy_multiplier(
    num_cells: int,
    exponent: float = 1.15,
    reference_cells: int = 4,
) -> float:
    """Return cell-count-driven analogical leveling / class-collapse hazard multiplier.

    - ``num_cells <= 1`` -> ``0.0`` (no multi-cell paradigm).
    - ``exponent <= 0`` -> ``1.0`` (cell-count scaling disabled).
    - Else -> ``clip(((num_cells - 1) / max(1, reference_cells - 1)) ** exponent, 0.22, 3.20)``.
    """
    if num_cells <= 1:
        return 0.0
    if float(exponent) <= 0.0:
        return 1.0
    ratio = float(num_cells - 1) / float(max(1, reference_cells - 1))
    return min(3.20, max(0.22, ratio ** float(exponent)))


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
    available_consonants: Sequence[str] | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    concept_rng_factory: Callable[[str, str], np.random.Generator] | None = None,
    cell_count_analogy_exponent: float = 0.0,
    e_i_coupling_strength: float = 0.0,
    contagion_leveled_cids: Collection[str] | None = None,
    contagion_migrated_cids: Collection[str] | None = None,
) -> ParadigmEvolutionResult:
    """Apply Kuryłowicz / Mańczak analogical leveling and inter-class productive migration.

    - **Operator A (Class-Contagion Intra-Paradigm Stem Leveling)**: groups multi-cell
      paradigms by ``(pos, class_id)``, processes concepts from highest ``stability_gamma``
      (least stable / lowest frequency) to lowest ``stability_gamma`` (most stable core),
      and boosts leveling probability within each class as peers level. When
      ``cell_count_analogy_exponent > 0``, scales each paradigm's stem-leveling hazard by
      ``compute_cell_count_analogy_multiplier(len(paradigm.cells), cell_count_analogy_exponent)``.
      Also performs simplex -> compound leveling when ``include_compound_leveling=True``.
    - **Operator B (Inter-Class Productive Migration)**: when ``templates`` is provided
      and ``class_migration_rate_per_ky > 0``, non-major-class entries can migrate into
      the productive ``cls_major`` template (with stability resistance and intra-class
      contagion), re-inflecting their current stem and emitting ``EdgeTag.ANALOGY``. When
      ``cell_count_analogy_exponent > 0``, scales each ``(pos, old_cls)`` migration hazard by
      ``M_cells(num_cells) * (1 + 0.60 * e_i_coupling_strength * max(0, e_score - 0.35))``.
    """
    eff_dt = max(0.0, float(dt_effective_ky))
    eff_lvl_rate = max(0.0, float(leveling_rate_per_ky))
    eff_mig_rate = max(0.0, float(class_migration_rate_per_ky))
    eff_cell_exp = max(0.0, float(cell_count_analogy_exponent))
    eff_ei_coupling = max(0.0, float(e_i_coupling_strength))

    base_prob = (
        float(leveling_probability)
        if leveling_probability is not None
        else (1.0 - math.exp(-eff_lvl_rate * eff_dt))
    )
    base_mig_prob = (
        1.0 - math.exp(-eff_mig_rate * eff_dt)
        if (templates is not None and eff_mig_rate > 0.0)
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
    migrated_cids: set[str] = set()
    applied_cell_multipliers: list[float] = []
    eff_contagion = max(0.0, float(class_contagion_strength))
    contagion_lvl_set = frozenset(contagion_leveled_cids) if contagion_leveled_cids is not None else None
    contagion_mig_set = frozenset(contagion_migrated_cids) if contagion_migrated_cids is not None else None

    def _record_affected_concept(cid_val: str) -> None:
        if cid_val not in affected_concept_set:
            affected_concept_set.add(cid_val)
            affected_concepts.append(cid_val)

    def _rng_for(op_tag: str, cid_val: str) -> np.random.Generator:
        if concept_rng_factory is not None:
            return concept_rng_factory(op_tag, cid_val)
        return rng

    # Index clean simplex citation root stems by etymon_id for simplex -> compound leveling.
    simplex_stem_by_etymon: dict[str, tuple[str, tuple[SegSlot, ...], WordForm]] = {}
    if base_prob > 0.0 and include_compound_leveling:
        for entry in lexemes.values():
            cit_form = entry.citation_forms[0]
            if cit_form.has_noise:
                continue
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
                if eff_cell_exp > 0.0:
                    n_par_cells = len(paradigm.cells)
                    m_cells = compute_cell_count_analogy_multiplier(
                        n_par_cells, exponent=eff_cell_exp
                    )
                    pos_e_score_a = max(0.0, (n_par_cells - 2) / 6.0)
                    e_load_a = max(0.0, pos_e_score_a - 0.35) * eff_ei_coupling
                    cohort_base_prob = (
                        float(leveling_probability) * m_cells
                        if leveling_probability is not None
                        else (1.0 - math.exp(-eff_lvl_rate * m_cells * (1.0 + 0.90 * e_load_a) * eff_dt))
                    )
                    base_res = leveling_resistance_multiplier(gamma)
                    eff_res = (
                        min(1.0, base_res + (1.0 - base_res) * min(0.80, 0.85 * e_load_a))
                        if e_load_a > 0.0
                        else base_res
                    )
                else:
                    cohort_base_prob = base_prob
                    eff_res = leveling_resistance_multiplier(gamma)
                eff_prob = min(1.0, cohort_base_prob * eff_res)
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
                    par_cell_specs: dict[str, ParadigmAffixSpec] = {}
                    if templates is not None and entry.pos in templates.templates:
                        par_tmpl_a = templates.for_pos_and_class(entry.pos, paradigm.class_id)
                        par_cell_specs = {cs.cell_id: cs for cs in par_tmpl_a.cells}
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
                            grammar=grammar,
                            available_vowels=available_vowels,
                            available_consonants=available_consonants,
                            cell_spec=par_cell_specs.get(cell.cell_id),
                            tone_realization_map=tone_realization_map,
                            tone_targets_map=tone_targets_map,
                            checked_tone_categories=checked_tone_categories,
                            tone_domain=tone_domain,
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
                        if eff_cell_exp > 0.0:
                            applied_cell_multipliers.append(m_cells)
                        leveled_classes.add(f"{pos.value}:{cls_id}")
                        if contagion_boosted:
                            contagion_boosted_count += 1

                if contagion_lvl_set is not None:
                    if cid in contagion_lvl_set:
                        leveled_in_cls += 1
                elif cid in intra_leveled_cids:
                    leveled_in_cls += 1

        # ------------------------------------------------------------------
        # Operator A2: Simplex -> Compound analogical leveling across shared etymon_id
        # ------------------------------------------------------------------
        if include_compound_leveling:
            for cid in sorted(lexemes):
                if cid in intra_leveled_cids:
                    continue
                entry = updated[cid]
                ent_par = entry.paradigm
                prof = concept_profiles.get(cid)
                gamma = prof.stability_gamma if prof is not None else 1.0
                if eff_cell_exp > 0.0 and ent_par is not None and len(ent_par.cells) >= 2:
                    m_cells = compute_cell_count_analogy_multiplier(
                        len(ent_par.cells), exponent=eff_cell_exp
                    )
                    cohort_base_prob = (
                        float(leveling_probability) * m_cells
                        if leveling_probability is not None
                        else (1.0 - math.exp(-eff_lvl_rate * m_cells * eff_dt))
                    )
                else:
                    cohort_base_prob = base_prob
                eff_prob = min(1.0, cohort_base_prob * leveling_resistance_multiplier(gamma))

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
                                        grammar=grammar,
                                        available_vowels=available_vowels,
                                        tone_realization_map=tone_realization_map,
                                        tone_targets_map=tone_targets_map,
                                        checked_tone_categories=checked_tone_categories,
                                        tone_domain=tone_domain,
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
                                    if eff_cell_exp > 0.0 and ent_par is not None and len(ent_par.cells) >= 2:
                                        applied_cell_multipliers.append(m_cells)
                                    break
                            else:
                                new_fid = f"F_{sanitize_id_fragment(cit_form.variety_id)}_{sanitize_id_fragment(cid)}_cmpdlvl{step_order}"
                                replaced = _replace_morph_slots_by_analogy(
                                    cit_form,
                                    cm.morph_id,
                                    simplex_slots,
                                    new_form_id=new_fid,
                                    model_form=simplex_form,
                                    grammar=grammar,
                                    available_vowels=available_vowels,
                                    tone_realization_map=tone_realization_map,
                                    tone_targets_map=tone_targets_map,
                                    checked_tone_categories=checked_tone_categories,
                                    tone_domain=tone_domain,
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
            if eff_cell_exp > 0.0:
                num_pos_cells = len(major_tpl.cells)
                m_mig_cells = compute_cell_count_analogy_multiplier(
                    num_pos_cells, exponent=eff_cell_exp
                )
                pos_e_score = max(0.0, (num_pos_cells - 2) / 6.0)
                e_load_b = max(0.0, pos_e_score - 0.35) * eff_ei_coupling
                mig_scale = m_mig_cells * (1.0 + 1.80 * e_load_b)
                cohort_mig_prob = 1.0 - math.exp(-eff_mig_rate * mig_scale * eff_dt)
            else:
                e_load_b = 0.0
                cohort_mig_prob = base_mig_prob

            for cid in group_cids:
                entry = updated[cid]
                paradigm = entry.paradigm
                if paradigm is None or paradigm.class_id == major_tpl.class_id:
                    continue
                prof = concept_profiles.get(cid)
                gamma = prof.stability_gamma if prof is not None else 1.0
                base_res_b = leveling_resistance_multiplier(gamma)
                eff_res_b = (
                    min(1.0, base_res_b + (1.0 - base_res_b) * min(0.75, 0.80 * e_load_b))
                    if e_load_b > 0.0
                    else base_res_b
                )
                p_mig = min(
                    0.90,
                    cohort_mig_prob
                    * eff_res_b
                    * (1.0 + 0.5 * eff_contagion * (migrated_in_cls / float(max(1, minor_cls_total)))),
                )
                mig_rng = _rng_for("mig", cid)
                did_migrate = False
                if float(mig_rng.random()) < p_mig:
                    stem_form = _extract_stem_form_from_paradigm(paradigm, old_tpl)
                    if stem_form is not None:
                        did_migrate = True
                if not did_migrate:
                    if contagion_mig_set is not None and cid in contagion_mig_set:
                        migrated_in_cls += 1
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
                    tone_domain=tone_domain,
                    grammar=grammar,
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
                        kept_form = old_cell.form
                        if grammar is not None and find_phonotactic_violations(
                            kept_form.slots, kept_form.boundaries, grammar
                        ):
                            kept_form = repair_form_phonotactic_violations(
                                kept_form,
                                grammar,
                                available_vowels=available_vowels,
                                tone_realization_map=tone_realization_map,
                                tone_targets_map=tone_targets_map,
                                checked_tone_categories=checked_tone_categories,
                                tone_domain=tone_domain,
                                syllabify_fn=mig_syllabify,
                            )
                        final_cells.append(
                            old_cell.model_copy(
                                update={"is_citation": is_cit_flag, "form": kept_form}
                            )
                        )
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
                migrated_cids.add(cid)
                if eff_cell_exp > 0.0:
                    applied_cell_multipliers.append(m_mig_cells)
                if contagion_mig_set is not None:
                    if cid in contagion_mig_set:
                        migrated_in_cls += 1
                else:
                    migrated_in_cls += 1
                class_migrations_count += 1

    events: tuple[SimulationEventTruth, ...] = ()
    if affected_concepts:
        ev_details: dict[str, str | int | float | bool | None] = {
            "operation": "analogical_leveling",
            "strategy": strategy,
            "leveled_concept_count": len(affected_concepts),
            "leveled_form_count": len(affected_form_ids),
            "contagion_boosted_count": contagion_boosted_count,
            "leveled_classes": ",".join(sorted(leveled_classes)),
            "class_migrations_count": class_migrations_count,
        }
        if applied_cell_multipliers:
            mean_mult = round(
                sum(applied_cell_multipliers) / float(len(applied_cell_multipliers)), 3
            )
            if abs(mean_mult - 1.0) > 1e-4:
                ev_details["cell_count_analogy_multiplier"] = mean_mult
        events = (
            SimulationEventTruth(
                event_id=event_id,
                branch_id=branch_id,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                event_kind="morphology",
                affected_concept_ids=tuple(affected_concepts),
                affected_form_ids=tuple(affected_form_ids),
                details=ev_details,
            ),
        )

    return ParadigmEvolutionResult(
        lexemes=updated,
        edges=tuple(edges),
        events=events,
        affected_concept_ids=tuple(affected_concepts),
        leveled_concept_ids=tuple(sorted(intra_leveled_cids)),
        migrated_concept_ids=tuple(sorted(migrated_cids)),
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
    target_concept_ids: Sequence[str] | None = None,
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
    if target_concept_ids is not None:
        eligible_set = set(candidates)
        selected_cids = [cid for cid in target_concept_ids if cid in eligible_set]
        if not selected_cids:
            return ParadigmEvolutionResult(lexemes=dict(lexemes))
    else:
        # Rank eroded / syncretized citation forms higher when taking a lexical subset.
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


# ---------------------------------------------------------------------------
# Quantitative E-Complexity vs. I-Complexity & Diachronic Feature CTMCs (v0.4)
# ---------------------------------------------------------------------------


def compute_pos_ei_complexity(
    lexemes: Mapping[str, LexemeEntry],
    templates: ParadigmTemplateSet,
    pos: PartOfSpeech,
) -> PosComplexityMetrics:
    """Compute E-complexity, I-complexity, and phonological erosion metrics for ``pos``.

    Follows the Ackerman & Malouf (2013) / Cotterell et al. (2019) E-vs-I framework:
    - ``e_score = max(0.0, (num_cells - 2) / 6.0)``
    - ``class_entropy`` = Shannon entropy (nats) of ``entry.paradigm.class_id`` across live lexemes
    - ``stem_allomorphy_rate`` = fraction of live multi-cell lexemes exhibiting root-stem
      variation across cells (plus latent template metaphony contribution when present)
    - ``i_score = 0.55 * (class_entropy / log(3)) + 0.45 * min(1.0, stem_allomorphy_rate / 0.40)``
    - ``eroded_cell_ids`` = non-citation cells homophonous with citation across ``>= 75%`` of lexemes
    """
    primary_tmpl = templates.templates.get(pos)
    pos_entries = [
        entry
        for entry in lexemes.values()
        if entry.pos is pos and entry.paradigm is not None
    ]
    if primary_tmpl is not None:
        num_cells = len(primary_tmpl.cells)
    elif pos_entries:
        num_cells = max(len(e.paradigm.cells) for e in pos_entries if e.paradigm is not None)
    else:
        num_cells = 1

    e_score = max(0.0, (num_cells - 2) / 6.0)

    class_counts: Counter[str] = Counter(
        e.paradigm.class_id for e in pos_entries if e.paradigm is not None
    )
    active_classes = len(class_counts)
    total_entries = sum(class_counts.values())
    if active_classes <= 1 or total_entries == 0:
        class_entropy = 0.0
    else:
        class_entropy = -sum(
            (cnt / float(total_entries)) * math.log(cnt / float(total_entries))
            for cnt in class_counts.values()
            if cnt > 0
        )

    # Precompute which class templates carry active fusional metaphony.
    template_has_metaphony: dict[str, bool] = {}
    if pos in templates.templates:
        for tmpl in templates.classes_for_pos(pos):
            template_has_metaphony[tmpl.class_id] = any(
                c.fusional_metaphony != "none" for c in tmpl.cells if not c.is_citation
            )

    multi_entries = [
        e for e in pos_entries if e.paradigm is not None and len(e.paradigm.cells) >= 2
    ]
    if num_cells <= 1:
        stem_allomorphy_rate = 0.0
    elif multi_entries:
        allomorphy_accum = 0.0
        for entry in multi_entries:
            par = entry.paradigm
            assert par is not None
            distinct_stems: set[tuple[str, ...]] = set()
            for cell in par.cells:
                rmid = _find_root_morph_id(cell.form, par.stem_etymon_id)
                if rmid is None:
                    continue
                span = _extract_morph_span(cell.form, rmid)
                if span is not None:
                    distinct_stems.add(tuple(s.symbol for s in span[2]))
            if len(distinct_stems) > 1:
                allomorphy_accum += 1.0
            elif template_has_metaphony.get(par.class_id, False):
                allomorphy_accum += 0.25
        stem_allomorphy_rate = min(1.0, allomorphy_accum / float(len(multi_entries)))
    elif template_has_metaphony:
        stem_allomorphy_rate = (
            sum(0.25 for has_m in template_has_metaphony.values() if has_m)
            / float(len(template_has_metaphony))
        )
    else:
        stem_allomorphy_rate = 0.0

    i_score = 0.55 * (class_entropy / math.log(3.0)) + 0.45 * min(
        1.0, stem_allomorphy_rate / 0.40
    )

    eroded_cells: list[str] = []
    if primary_tmpl is not None and num_cells >= 2 and multi_entries:
        non_cit_ids = [
            c.cell_id for c in primary_tmpl.cells if c.cell_id != primary_tmpl.citation_cell_id
        ]
        non_cit_set = set(non_cit_ids)
        seen_by_cell: Counter[str] = Counter()
        hom_by_cell: Counter[str] = Counter()
        for entry in multi_entries:
            par = entry.paradigm
            assert par is not None
            cit_cell = next(
                (c for c in par.cells if c.cell_id == par.citation_cell_id),
                None,
            )
            if cit_cell is None:
                continue
            cit_n_slots = len(cit_cell.form.slots)
            cit_toks: tuple[str, ...] | None = None
            for c in par.cells:
                cid_c = c.cell_id
                if cid_c not in non_cit_set:
                    continue
                seen_by_cell[cid_c] += 1
                if len(c.form.slots) != cit_n_slots:
                    continue
                if cit_toks is None:
                    cit_toks = cit_cell.form.serialize_tokens()
                if c.form.serialize_tokens() == cit_toks:
                    hom_by_cell[cid_c] += 1
        for cell_id in non_cit_ids:
            seen = seen_by_cell[cell_id]
            if seen > 0 and (hom_by_cell[cell_id] / float(seen)) >= 0.75:
                eroded_cells.append(cell_id)
        homophonous_fraction = len(eroded_cells) / float(max(1, len(non_cit_ids)))
    else:
        homophonous_fraction = 0.0

    return PosComplexityMetrics(
        pos=pos,
        num_cells=num_cells,
        e_score=e_score,
        active_classes=active_classes,
        class_entropy=class_entropy,
        stem_allomorphy_rate=stem_allomorphy_rate,
        i_score=i_score,
        homophonous_cell_fraction=homophonous_fraction,
        eroded_cell_ids=tuple(eroded_cells),
    )


def _is_paradigm_affix_skeleton_valid(
    skeleton: str,
    grammar: SyllabificationGrammar | None,
    *,
    role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX],
) -> bool:
    """Return True iff an inflectional affix CV ``skeleton`` respects ``grammar`` bounds."""
    if grammar is None:
        return True
    if "V" in skeleton:
        if grammar.max_coda == 0 and not skeleton.endswith("V"):
            return False
        first_v = skeleton.find("V")
        if first_v > grammar.max_onset:
            return False
        return is_skeleton_licit_for_grammar(skeleton, grammar)
    if skeleton == "C":
        if role is MorphRole.PREFIX:
            return grammar.max_onset >= 2 and grammar.max_coda >= 1
        return grammar.max_coda >= 1
    return False


def _erode_donor_root_for_paradigm_affix(
    src_syms: Sequence[str],
    *,
    role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX],
    available_consonants: frozenset[str],
    available_vowels: frozenset[str],
    grammar: SyllabificationGrammar | None = None,
) -> tuple[str, ...]:
    """Deterministically erode a lexical donor root into a 1-syllable inflectional affix (1..3 segs)."""
    if not src_syms:
        return ()

    canon_syms: list[str] = []
    tags: list[str] = []
    for raw in src_syms:
        sym = validate_bipa_token(raw, allow_chao_tone=False)
        canon_syms.append(sym)
        fv = get_feature_vector(sym)
        if fv["syllabic"] == "+" and sym in available_vowels:
            tags.append("V")
        elif fv["syllabic"] == "-" and sym in available_consonants:
            tags.append("C")
        else:
            tags.append("?")

    n = len(canon_syms)
    candidates: list[tuple[int, int, str, tuple[str, ...]]] = []
    for start in range(n):
        for length in (1, 2, 3):
            end = start + length
            if end > n:
                break
            sub_tags = tags[start:end]
            if "?" in sub_tags or sub_tags.count("V") != 1:
                continue
            pat = "".join(sub_tags)
            if not _is_paradigm_affix_skeleton_valid(pat, grammar, role=role):
                continue
            candidates.append((start, end, pat, tuple(canon_syms[start:end])))

    if candidates:
        if role is MorphRole.PREFIX:
            pat_priority = {"CV": 0, "V": 1, "VC": 2, "CVC": 3, "CCV": 4, "VCC": 5}
            best = min(
                candidates,
                key=lambda item: (
                    0 if (item[0] == 0 and item[2] in {"CV", "V", "VC"}) else 1,
                    pat_priority.get(item[2], 6),
                    item[0],
                    len(item[3]),
                ),
            )
            return best[3]
        pat_priority_suf = {"CV": 0, "VC": 1, "V": 2, "CVC": 3, "CCV": 4, "VCC": 5}
        best = min(
            candidates,
            key=lambda item: (
                pat_priority_suf.get(item[2], 6),
                0 if item[1] == n else (1 if item[0] == 0 else 2),
                -item[0],
                len(item[3]),
            ),
        )
        return best[3]

    if role is MorphRole.PREFIX:
        if _is_paradigm_affix_skeleton_valid("C", grammar, role=role):
            for sym, tag in zip(canon_syms, tags, strict=True):
                if tag == "C":
                    return (sym,)
    elif _is_paradigm_affix_skeleton_valid("C", grammar, role=role):
        for sym, tag in zip(reversed(canon_syms), reversed(tags), strict=True):
            if tag == "C":
                return (sym,)
    return ()


def _noun_gain_transitions(
    state: NounFeatureState,
) -> list[tuple[str, str, NounFeatureState, float]]:
    """Return valid single-axis nominal feature gain transitions ``(axis, new_val, next_state, weight)``."""
    out: list[tuple[str, str, NounFeatureState, float]] = []
    if state.number == "unmarked":
        out.append(("number", "sg_pl", state.model_copy(update={"number": "sg_pl"}), 1.40))
    elif state.number == "sg_pl":
        out.append(("number", "sg_du_pl", state.model_copy(update={"number": "sg_du_pl"}), 0.45))

    if state.core_case == "direct_only":
        out.append(("core_case", "nom_acc", state.model_copy(update={"core_case": "nom_acc"}), 1.15))

    periph_next: dict[str, tuple[Literal["gen", "gen_loc", "gen_loc_dat", "gen_loc_dat_ins"], float]] = {
        "none": ("gen", 1.00),
        "gen": ("gen_loc", 0.95),
        "gen_loc": ("gen_loc_dat", 0.85),
        "gen_loc_dat": ("gen_loc_dat_ins", 0.70),
    }
    if state.peripheral_case in periph_next:
        nxt, w = periph_next[state.peripheral_case]
        out.append(("peripheral_case", nxt, state.model_copy(update={"peripheral_case": nxt}), w))

    if state.number != "unmarked":
        if state.plural_case == "none" and (state.core_case == "nom_acc" or state.peripheral_case != "none"):
            out.append(("plural_case", "obl", state.model_copy(update={"plural_case": "obl"}), 0.95))
        elif state.plural_case == "obl" and state.peripheral_case != "none":
            out.append(("plural_case", "obl_gen", state.model_copy(update={"plural_case": "obl_gen"}), 0.75))
        elif state.plural_case == "obl_gen" and state.peripheral_case in ("gen_loc", "gen_loc_dat", "gen_loc_dat_ins"):
            out.append(("plural_case", "obl_gen_loc", state.model_copy(update={"plural_case": "obl_gen_loc"}), 0.55))
    return out


def _noun_loss_transitions(
    state: NounFeatureState,
) -> list[tuple[str, str, NounFeatureState, float]]:
    """Return valid single-axis nominal feature loss transitions weighted by Blake's hierarchy & Greenberg U34."""
    out: list[tuple[str, str, NounFeatureState, float]] = []
    if state.number == "sg_du_pl":
        out.append(("number", "sg_pl", state.model_copy(update={"number": "sg_pl"}), 2.20))
    elif state.number == "sg_pl" and state.plural_case == "none":
        out.append(("number", "unmarked", state.model_copy(update={"number": "unmarked"}), 0.75))

    pl_prev: dict[str, tuple[Literal["none", "obl", "obl_gen"], float]] = {
        "obl_gen_loc": ("obl_gen", 1.80),
        "obl_gen": ("obl", 1.50),
        "obl": ("none", 1.20),
    }
    if state.plural_case in pl_prev:
        prv, w = pl_prev[state.plural_case]
        out.append(("plural_case", prv, state.model_copy(update={"plural_case": prv}), w))

    periph_prev: dict[str, tuple[Literal["none", "gen", "gen_loc", "gen_loc_dat"], float]] = {
        "gen_loc_dat_ins": ("gen_loc_dat", 2.00),
        "gen_loc_dat": ("gen_loc", 1.60),
        "gen_loc": ("gen", 1.30),
        "gen": ("none", 1.00),
    }
    if state.peripheral_case in periph_prev:
        prv, w = periph_prev[state.peripheral_case]
        upd: dict[str, Any] = {"peripheral_case": prv}
        if prv == "none" and state.plural_case in ("obl_gen", "obl_gen_loc"):
            upd["plural_case"] = "obl"
        elif prv == "gen" and state.plural_case == "obl_gen_loc":
            upd["plural_case"] = "obl_gen"
        out.append(("peripheral_case", prv, state.model_copy(update=upd), w))

    if state.core_case == "nom_acc":
        w_core = 0.65 if state.peripheral_case == "none" else 0.40
        out.append(("core_case", "direct_only", state.model_copy(update={"core_case": "direct_only"}), w_core))
    return out


def _verb_gain_transitions(
    state: VerbFeatureState,
) -> list[tuple[str, str, VerbFeatureState, float]]:
    """Return valid single-axis verbal feature gain transitions ``(axis, new_val, next_state, weight)``."""
    out: list[tuple[str, str, VerbFeatureState, float]] = []
    if state.tense == "nonpast":
        out.append(("tense", "prs_pst", state.model_copy(update={"tense": "prs_pst"}), 1.40))
    elif state.tense == "prs_pst":
        out.append(("tense", "prs_pst_fut", state.model_copy(update={"tense": "prs_pst_fut"}), 0.85))

    if state.aspect == "unmarked":
        out.append(("aspect", "pfv", state.model_copy(update={"aspect": "pfv"}), 1.20))

    if state.person_number == "3sg_only":
        out.append(("person_number", "1sg_3sg", state.model_copy(update={"person_number": "1sg_3sg"}), 1.00))
    elif state.person_number == "1sg_3sg":
        out.append(("person_number", "123sg_pl", state.model_copy(update={"person_number": "123sg_pl"}), 0.65))

    if state.mood_nonfinite == "finite_only":
        out.append(("mood_nonfinite", "imp", state.model_copy(update={"mood_nonfinite": "imp"}), 0.95))
    elif state.mood_nonfinite == "imp":
        out.append(("mood_nonfinite", "imp_ptcp", state.model_copy(update={"mood_nonfinite": "imp_ptcp"}), 0.85))
    return out


def _verb_loss_transitions(
    state: VerbFeatureState,
) -> list[tuple[str, str, VerbFeatureState, float]]:
    """Return valid single-axis verbal feature loss transitions weighted by TAM markedness."""
    out: list[tuple[str, str, VerbFeatureState, float]] = []
    if state.tense == "prs_pst_fut":
        out.append(("tense", "prs_pst", state.model_copy(update={"tense": "prs_pst"}), 1.90))
    elif state.tense == "prs_pst":
        out.append(("tense", "nonpast", state.model_copy(update={"tense": "nonpast"}), 0.70))

    if state.mood_nonfinite == "imp_ptcp":
        out.append(("mood_nonfinite", "imp", state.model_copy(update={"mood_nonfinite": "imp"}), 1.70))
    elif state.mood_nonfinite == "imp":
        out.append(("mood_nonfinite", "finite_only", state.model_copy(update={"mood_nonfinite": "finite_only"}), 1.40))

    if state.person_number == "123sg_pl":
        out.append(("person_number", "1sg_3sg", state.model_copy(update={"person_number": "1sg_3sg"}), 1.80))
    elif state.person_number == "1sg_3sg":
        out.append(("person_number", "3sg_only", state.model_copy(update={"person_number": "3sg_only"}), 1.10))

    if state.aspect == "pfv":
        out.append(("aspect", "unmarked", state.model_copy(update={"aspect": "unmarked"}), 1.10))
    return out


def _mint_affix_spec_for_gain(
    *,
    pos: PartOfSpeech,
    cell_id: str,
    features: tuple[str, ...],
    profile: MorphologyProfile,
    class_id: str,
    consonants: Sequence[str],
    vowels: Sequence[str],
    used_affixes: set[tuple[str, ...]],
    rng: np.random.Generator,
    branch_frag: str,
    step_order: int,
    grammaticalization_probability: float,
    donor_lexemes: Mapping[str, LexemeEntry] | None,
    priors: BundledPriors | None,
    eff_tone_map: Mapping[str, str] | None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    eff_policy: AffixTonePolicy,
    eff_checked: Sequence[str],
    eff_domain: ToneDomain | None = None,
    grammar: SyllabificationGrammar | None,
) -> tuple[ParadigmAffixSpec, bool, str | None, str | None, str | None]:
    """Mint a ``ParadigmAffixSpec`` for a newly gained cell via donor grammaticalization or phonotactic sampling."""
    if (
        pos is PartOfSpeech.VERB
        and cell_id in ("pfv", "fut_3sg")
        and profile is not MorphologyProfile.FUSIONAL
        and float(rng.random()) < 0.20
    ):
        role: Literal[MorphRole.PREFIX, MorphRole.SUFFIX] = MorphRole.PREFIX
    else:
        role = MorphRole.SUFFIX

    segs: tuple[str, ...] = ()
    grammaticalized = False
    donor_etymon_id: str | None = None
    donor_concept_id: str | None = None
    donor_source_form: str | None = None

    if (
        donor_lexemes
        and float(grammaticalization_probability) > 0.0
        and float(rng.random()) < float(grammaticalization_probability)
    ):
        avail_c = frozenset(consonants)
        avail_v = frozenset(vowels)
        donor_keys = sorted(donor_lexemes)
        weights: list[float] = []
        raw_extracts: list[tuple[tuple[SegSlot, ...], str, str]] = []
        for d_cid in donor_keys:
            d_entry = donor_lexemes[d_cid]
            d_form = d_entry.citation_forms[0]
            root_mid = _find_root_morph_id(d_form, d_form.etymon_id)
            root_slots = (
                tuple(s for s in d_form.slots if s.morph_id == root_mid)
                if root_mid is not None
                else d_form.slots
            ) or d_form.slots
            w = 1.0
            if d_entry.pos is PartOfSpeech.FUNCTION:
                w *= 3.0
            if len(root_slots) <= 4:
                w *= 2.0
            weights.append(w)
            root_m = next((m for m in d_form.morphs if m.morph_id == root_mid), d_form.morphs[0])
            raw_extracts.append((root_slots, root_m.etymon_id, d_cid))

        probs = np.array(weights, dtype=np.float64)
        probs /= float(np.sum(probs))
        for _ in range(4):
            picked = int(rng.choice(len(donor_keys), p=probs))
            root_slots, src_ety, src_cid = raw_extracts[picked]
            src_syms = tuple(validate_bipa_token(s.symbol, allow_chao_tone=False) for s in root_slots)
            src_form_str = " ".join(src_syms)
            eroded = _erode_donor_root_for_paradigm_affix(
                src_syms,
                role=role,
                available_consonants=avail_c,
                available_vowels=avail_v,
                grammar=grammar,
            )
            if eroded and eroded not in used_affixes:
                segs = eroded
                used_affixes.add(segs)
                grammaticalized = True
                donor_etymon_id = src_ety
                donor_concept_id = src_cid
                donor_source_form = src_form_str
                break

    if not segs:
        if profile is MorphologyProfile.FUSIONAL:
            raw_skels: tuple[str, ...] = ("CV", "C", "V", "VC")
        elif role is MorphRole.PREFIX:
            raw_skels = ("CV", "CV", "V")
        else:
            raw_skels = ("CV", "CV", "CVC", "C", "VC", "V")
        if grammar is not None:
            valid_skels = tuple(
                s for s in raw_skels if _is_affix_skeleton_allowed_by_grammar(s, grammar)
            )
            skels = valid_skels or (("V",) if grammar.max_onset == 0 else ("CV", "V"))
        else:
            skels = raw_skels
        segs = _sample_distinct_affix_segments(
            skels, consonants, vowels, used_affixes, rng, priors=priors, grammar=grammar
        )

    affix_etymon = (
        donor_etymon_id
        if grammaticalized and donor_etymon_id is not None
        else f"ETY_AFFIX_{pos.value.upper()}_{cell_id}_{branch_frag}_{step_order}"
    )

    metaphony: Literal["none", "front", "raise", "round"] = "none"
    early_fuse = False
    if profile is MorphologyProfile.FUSIONAL and class_id in ("cls_minor", "cls_archaic"):
        metaphony_choices: tuple[Literal["front", "raise", "round"], ...] = ("front", "raise", "round")
        if float(rng.random()) < (0.50 if class_id == "cls_archaic" else 0.30):
            metaphony = metaphony_choices[int(rng.integers(0, len(metaphony_choices)))]
        early_fuse = float(rng.random()) < (0.45 if class_id == "cls_archaic" else 0.25)

    t_targets, t_chao, t_cat = _pick_optional_affix_tone(
        segs,
        eff_tone_map,
        tone_targets_map,
        rng,
        affix_tone_policy=eff_policy,
        checked_tone_categories=eff_checked,
        tone_domain=eff_domain,
    )
    pv_segs = _build_post_vowel_hiatus_allomorph(
        segs, role=role, consonants=consonants, grammar=grammar
    )
    spec = ParadigmAffixSpec(
        cell_id=cell_id,
        features=features,
        is_citation=False,
        role=role,
        etymon_id=affix_etymon,
        segments=segs,
        post_vowel_segments=pv_segs,
        tone_targets=t_targets,
        surface_chao=t_chao,
        tone_category=t_cat,
        fusional_metaphony=metaphony,
        early_fuse=early_fuse,
    )
    return spec, grammaticalized, donor_etymon_id, donor_concept_id, donor_source_form


def _apply_compact_class_split(
    *,
    pos: PartOfSpeech,
    lexemes: dict[str, LexemeEntry],
    templates: ParadigmTemplateSet,
    consonants: Sequence[str],
    vowels: Sequence[str],
    branch_id: str,
    safe_branch: str,
    step_order: int,
    time_from_root_ky: float,
    rng: np.random.Generator,
    priors: BundledPriors | None,
    concept_profiles: Mapping[str, ConceptProfile] | None,
    eff_tone_map: Mapping[str, str] | None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None,
    eff_policy: AffixTonePolicy,
    eff_checked: Sequence[str],
    eff_domain: ToneDomain | None = None,
    grammar: SyllabificationGrammar | None,
    syllabify_fn: SyllabifyFn | None,
    edge_counter_start: int,
) -> tuple[
    dict[str, LexemeEntry],
    ParadigmTemplateSet,
    list[DerivationEdge],
    list[SimulationEventTruth],
    list[str],
    int,
]:
    """Split a phonologically conditioned or stable subset of ``cls_major`` into a minor/archaic class."""
    existing_classes = templates.classes_for_pos(pos)
    existing_ids = {t.class_id for t in existing_classes}
    new_cls_id = "cls_minor" if "cls_minor" not in existing_ids else "cls_archaic"
    major_tpl = templates.for_pos(pos)

    major_cids = sorted(
        cid
        for cid, ent in lexemes.items()
        if ent.pos is pos
        and ent.paradigm is not None
        and len(ent.paradigm.cells) >= 2
        and ent.paradigm.class_id == major_tpl.class_id
    )
    if len(major_cids) < 4:
        return lexemes, templates, [], [], [], edge_counter_start

    # Prefer phonological stem-final conditioning (vowel-final vs consonant-final); fall back to stability core.
    vowel_final: list[str] = []
    cons_final: list[str] = []
    for cid in major_cids:
        par = lexemes[cid].paradigm
        assert par is not None
        stem_f = _extract_stem_form_from_paradigm(par, major_tpl)
        if stem_f is not None and stem_f.slots:
            if get_feature_vector(stem_f.slots[-1].symbol)["syllabic"] == "+":
                vowel_final.append(cid)
            else:
                cons_final.append(cid)

    n_maj = len(major_cids)
    split_cids: list[str] = []
    condition = "stability_core"
    for cond_name, group in (("vowel_final", vowel_final), ("consonant_final", cons_final)):
        frac = len(group) / float(n_maj)
        if len(group) >= 2 and 0.20 <= frac <= 0.55 and (n_maj - len(group)) >= 2:
            split_cids = group
            condition = cond_name
            break

    if not split_cids:
        ordered_stable = sorted(
            major_cids,
            key=lambda c: (
                float(concept_profiles[c].stability_gamma)
                if concept_profiles is not None and c in concept_profiles
                else 1.0,
                c,
            ),
        )
        take = max(2, min(n_maj // 2, int(round(0.30 * n_maj))))
        split_cids = ordered_stable[:take]

    used_affixes = {c.segments for t in existing_classes for c in t.cells if c.segments}
    metaphony_choices: tuple[Literal["front", "raise", "round"], ...] = ("front", "raise", "round")
    raw_skels: tuple[str, ...] = ("CV", "C", "V", "VC")
    if grammar is not None:
        valid_skels = tuple(
            s for s in raw_skels if _is_affix_skeleton_allowed_by_grammar(s, grammar)
        )
        skels = valid_skels or (("V",) if grammar.max_onset == 0 else ("CV", "V"))
    else:
        skels = raw_skels

    non_cit_indices = [i for i, c in enumerate(major_tpl.cells) if not c.is_citation]
    if not non_cit_indices:
        return lexemes, templates, [], [], [], edge_counter_start

    n_mutate = min(len(non_cit_indices), 2)
    mut_indices = set(
        int(non_cit_indices[int(idx)])
        for idx in rng.choice(len(non_cit_indices), size=n_mutate, replace=False)
    )
    new_specs: list[ParadigmAffixSpec] = []
    for idx, base_spec in enumerate(major_tpl.cells):
        if idx in mut_indices:
            new_segs = _sample_distinct_affix_segments(
                skels, consonants, vowels, used_affixes, rng, priors=priors
            )
            pick_meta = metaphony_choices[int(rng.integers(0, len(metaphony_choices)))]
            t_targets, t_chao, t_cat = _pick_optional_affix_tone(
                new_segs,
                eff_tone_map,
                tone_targets_map,
                rng,
                affix_tone_policy=eff_policy,
                checked_tone_categories=eff_checked,
                tone_domain=eff_domain,
            )
            new_specs.append(
                base_spec.model_copy(
                    update={
                        "etymon_id": f"ETY_AFFIX_{pos.value.upper()}_{base_spec.cell_id}_{new_cls_id}_{safe_branch}_{step_order}",
                        "segments": new_segs,
                        "post_vowel_segments": _build_post_vowel_hiatus_allomorph(
                            new_segs, role=MorphRole.SUFFIX, consonants=consonants, grammar=grammar
                        ),
                        "role": MorphRole.SUFFIX,
                        "tone_targets": t_targets,
                        "surface_chao": t_chao,
                        "tone_category": t_cat,
                        "fusional_metaphony": pick_meta,
                        "early_fuse": new_cls_id == "cls_archaic" or float(rng.random()) < 0.35,
                    }
                )
            )
        else:
            new_specs.append(base_spec)

    new_tmpl = ParadigmTemplate(
        template_id=f"TMPL_{templates.profile.value.upper()}_{pos.value.upper()}_{new_cls_id.upper()}_{safe_branch}_{step_order}",
        profile=templates.profile,
        pos=pos,
        class_id=new_cls_id,
        citation_cell_id=major_tpl.citation_cell_id,
        cells=tuple(new_specs),
    )

    new_class_templates = dict(templates.class_templates)
    new_class_templates[pos] = tuple(existing_classes) + (new_tmpl,)
    updated_templates = templates.model_copy(update={"class_templates": new_class_templates})

    updated_lex = dict(lexemes)
    event_id = f"EVT_CLSSPLIT_{safe_branch}_{step_order}_{pos.value.upper()}"
    edges: list[DerivationEdge] = []
    affected_cids: list[str] = []
    affected_fids: list[str] = []
    edge_counter = edge_counter_start
    split_syllabify = syllabify_fn if syllabify_fn is not None else syllabify_word

    for cid in split_cids:
        entry = updated_lex[cid]
        par = entry.paradigm
        if par is None:
            continue
        stem_form = _extract_stem_form_from_paradigm(par, major_tpl)
        if stem_form is None:
            continue
        prefix = f"F_{sanitize_id_fragment(stem_form.variety_id)}_{sanitize_id_fragment(cid)}_spl{step_order}"
        reinflected = inflect_stem(
            stem_form,
            new_tmpl,
            variety_id=stem_form.variety_id,
            concept_id=cid,
            form_id_prefix=prefix,
            available_vowels=vowels,
            affix_tone_policy=eff_policy,
            tone_realization_map=eff_tone_map,
            tone_targets_map=tone_targets_map,
            checked_tone_categories=eff_checked,
            tone_domain=eff_domain,
            grammar=grammar,
            syllabify_fn=split_syllabify,
        )
        old_cells_by_id = {c.cell_id: c for c in par.cells}
        target_cit_id = (
            par.citation_cell_id
            if any(c.cell_id == par.citation_cell_id for c in reinflected.cells)
            else reinflected.citation_cell_id
        )
        final_cells: list[ParadigmCell] = []
        note = f"paradigm_class_split:{pos.value}:cls_major->{new_cls_id}:{condition}"
        for new_c in reinflected.cells:
            is_cit = new_c.cell_id == target_cit_id
            old_c = old_cells_by_id.get(new_c.cell_id)
            if (
                old_c is not None
                and old_c.form.serialize_tokens() == new_c.form.serialize_tokens()
                and tuple((m.role, m.etymon_id) for m in old_c.form.morphs)
                == tuple((m.role, m.etymon_id) for m in new_c.form.morphs)
            ):
                final_cells.append(old_c.model_copy(update={"is_citation": is_cit}))
                continue
            final_cells.append(new_c.model_copy(update={"is_citation": is_cit}))
            affected_fids.append(new_c.form.form_id)
            src_f = old_c.form if old_c is not None else old_cells_by_id[par.citation_cell_id].form
            edges.append(
                DerivationEdge(
                    edge_id=f"E_{safe_branch}_{step_order}_PFE_{edge_counter}",
                    branch_id=branch_id,
                    event_id=event_id,
                    tag=EdgeTag.ANALOGY,
                    source_form_id=src_f.form_id,
                    target_form_id=new_c.form.form_id,
                    source_slot_ids=tuple(s.slot_id for s in src_f.slots),
                    target_slot_ids=tuple(s.slot_id for s in new_c.form.slots),
                    note=note,
                )
            )
            edge_counter += 1

        final_par = reinflected.model_copy(
            update={
                "class_id": new_cls_id,
                "citation_cell_id": target_cit_id,
                "cells": tuple(final_cells),
            }
        )
        cit_cell = next(c for c in final_par.cells if c.cell_id == target_cit_id)
        updated_lex[cid] = entry.model_copy(
            update={
                "paradigm": final_par,
                "citation_forms": (cit_cell.form,) + entry.citation_forms[1:],
            }
        )
        affected_cids.append(cid)

    if not affected_cids:
        return lexemes, templates, [], [], [], edge_counter_start

    metrics_after = compute_pos_ei_complexity(updated_lex, updated_templates, pos)
    events = [
        SimulationEventTruth(
            event_id=event_id,
            branch_id=branch_id,
            step_order=step_order,
            time_from_root_ky=time_from_root_ky,
            event_kind="morphology",
            affected_concept_ids=tuple(affected_cids),
            affected_form_ids=tuple(affected_fids),
            details={
                "operation": "paradigm_class_split",
                "pos": pos.value,
                "new_class_id": new_cls_id,
                "condition": condition,
                "split_count": len(affected_cids),
                "num_cells": metrics_after.num_cells,
                "e_score": round(metrics_after.e_score, 3),
                "i_score": round(metrics_after.i_score, 3),
            },
        )
    ]
    return updated_lex, updated_templates, edges, events, affected_cids, edge_counter


def apply_paradigm_feature_evolution(
    lexemes: Mapping[str, LexemeEntry],
    templates: ParadigmTemplateSet,
    consonants: Sequence[str],
    vowels: Sequence[str],
    *,
    branch_id: str,
    step_order: int,
    time_from_root_ky: float,
    dt_effective_ky: float,
    morphology_config: MorphologyConfig,
    rng: np.random.Generator,
    priors: BundledPriors | None = None,
    donor_lexemes: Mapping[str, LexemeEntry] | None = None,
    concept_profiles: Mapping[str, ConceptProfile] | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    inventory: Any | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
    target_pos: PartOfSpeech | None = None,
    forced_operation: Literal["gain", "loss", "split"] | None = None,
    active_citation_cell_by_pos: Mapping[PartOfSpeech, str] | None = None,
) -> ParadigmFeatureEvolutionResult:
    """Evolve nominal and verbal morphosyntactic feature states with Ackerman–Malouf E–I coupling.

    Executes one branch-segment CTMC step across ``PartOfSpeech.NOUN`` and ``PartOfSpeech.VERB``:
    - **Feature Gain** (``paradigm_feature_gain``): adds a morphosyntactic distinction (up to
      ``max_paradigm_cells``), minting new affixes via donor grammaticalization or phonotactic
      sampling, sharing exponents across classes under high ``E`` / non-fusional profiles,
      and respecting lineage-level ``retired_cells`` anti-collision hygiene.
    - **Feature Loss / Syncretism** (``paradigm_feature_loss``): removes peripheral or
      phonologically eroded distinctions first (Blake's hierarchy & Greenberg U34), retiring
      dropped cell IDs and emitting ``EdgeTag.CITATION_SHIFT`` if a lexeme's citation cell dropped.
    - **Compact Low-E Class Split** (``paradigm_class_split``): when ``2 <= num_cells <= 4``,
      ``active_class_templates < 3``, and ``i_score < 0.65``, allows phonological stem-conditioned
      inflectional class innovation so compact paradigms can build authentic ``I``-complexity.
    """
    if not morphology_config.paradigm_evolution_enabled and forced_operation is None:
        return ParadigmFeatureEvolutionResult(lexemes=dict(lexemes), templates=templates)
    eff_dt = max(0.0, float(dt_effective_ky))
    if eff_dt <= 0.0 and forced_operation is None:
        return ParadigmFeatureEvolutionResult(lexemes=dict(lexemes), templates=templates)

    clean_c = tuple(dict.fromkeys(validate_bipa_token(c) for c in consonants))
    clean_v = tuple(dict.fromkeys(validate_bipa_token(v) for v in vowels))
    if not clean_c or not clean_v:
        return ParadigmFeatureEvolutionResult(lexemes=dict(lexemes), templates=templates)

    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    eff_policy = templates.affix_tone_policy
    if eff_policy is AffixTonePolicy.TONELESS and inventory is not None:
        inv_pol = getattr(inventory, "affix_tone_policy", AffixTonePolicy.TONELESS)
        if eff_tone_map:
            eff_policy = inv_pol
    eff_checked = tuple(checked_tone_categories)
    if not eff_checked and inventory is not None:
        eff_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())
    eff_domain = tone_domain
    if eff_domain is None and inventory is not None:
        eff_domain = getattr(inventory, "tone_domain", None)

    safe_branch = sanitize_id_fragment(branch_id)
    updated_lex: dict[str, LexemeEntry] = dict(lexemes)
    current_templates = templates
    all_edges: list[DerivationEdge] = []
    all_events: list[SimulationEventTruth] = []
    affected_cids: list[str] = []
    affected_cid_set: set[str] = set()
    edge_counter = 0

    def _record_cids(cids: Sequence[str]) -> None:
        for cid_val in cids:
            if cid_val not in affected_cid_set:
                affected_cid_set.add(cid_val)
                affected_cids.append(cid_val)

    pos_sequence: tuple[PartOfSpeech, ...] = (
        (target_pos,)
        if target_pos in (PartOfSpeech.NOUN, PartOfSpeech.VERB)
        else (PartOfSpeech.NOUN, PartOfSpeech.VERB)
    )
    coupling = max(0.0, float(morphology_config.e_i_coupling_strength))
    max_cells = max(1, int(morphology_config.max_paradigm_cells))
    evol_syllabify = syllabify_fn if syllabify_fn is not None else syllabify_word

    for pos in pos_sequence:
        if pos not in current_templates.templates:
            continue
        if (
            current_templates.profile is MorphologyProfile.ISOLATING
            and not morphology_config.allow_isolating_grammaticalization
            and forced_operation is None
        ):
            continue

        primary_tmpl = current_templates.for_pos(pos)
        current_cell_ids = tuple(c.cell_id for c in primary_tmpl.cells)
        current_cell_set = set(current_cell_ids)
        was_one_cell_citation = current_cell_ids == ("citation",)
        retired_set = set(current_templates.retired_cells.get(pos, ()))
        catalog = NOUN_FEATURE_CATALOG if pos is PartOfSpeech.NOUN else VERB_FEATURE_CATALOG
        canonical_cit_id = "nom_sg" if pos is PartOfSpeech.NOUN else "prs_3sg"

        state: NounFeatureState | VerbFeatureState
        if pos is PartOfSpeech.NOUN:
            state = (
                current_templates.noun_features
                if current_templates.noun_features is not None
                else NounFeatureState.from_cell_ids(current_cell_ids)
            )
            raw_gains = _noun_gain_transitions(state)
            raw_losses = _noun_loss_transitions(state)
        else:
            state = (
                current_templates.verb_features
                if current_templates.verb_features is not None
                else VerbFeatureState.from_cell_ids(current_cell_ids)
            )
            raw_gains = _verb_gain_transitions(state)
            raw_losses = _verb_loss_transitions(state)

        metrics = compute_pos_ei_complexity(updated_lex, current_templates, pos)
        eroded_set = set(metrics.eroded_cell_ids)

        # Filter eligible gain transitions (respect max_paradigm_cells & retired_cells anti-collision).
        eligible_gains: list[tuple[str, str, Any, tuple[str, ...], float]] = []
        for axis, new_val, next_state, weight in raw_gains:
            next_cells = next_state.active_cell_ids()
            if was_one_cell_citation:
                added = tuple(c for c in next_cells if c != canonical_cit_id and c != "citation")
                projected_n = 1 + len(added)
            else:
                added = tuple(c for c in next_cells if c not in current_cell_set and c != "citation")
                projected_n = len(current_cell_ids) + len(added)
            if not added or projected_n > max_cells:
                continue
            if any(c in retired_set for c in added):
                continue
            eligible_gains.append((axis, new_val, next_state, added, weight))

        # Filter eligible loss transitions (must drop >= 1 cell while preserving >= 1 surviving cell,
        # respect PFE_GAIN->PFE_LOSS cooldown, and never delete the currently active modal shifted
        # citation_cell_id during normal simulation — FAM_01 Medium #4!).
        pos_gained_hist = current_templates.gained_cell_history.get(pos, {})
        protected_cit_cells: set[str] = set()
        if forced_operation is None:
            cit_counts = Counter(
                ent.paradigm.citation_cell_id
                for ent in updated_lex.values()
                if ent.pos is pos and ent.paradigm is not None
            )
            if cit_counts:
                modal_cit_id, _ = max(cit_counts.items(), key=lambda kv: (kv[1], kv[0]))
                protected_cit_cells.add(modal_cit_id)
            if active_citation_cell_by_pos and pos in active_citation_cell_by_pos:
                protected_cit_cells.add(active_citation_cell_by_pos[pos])
        eligible_losses: list[tuple[str, str, Any, tuple[str, ...], float]] = []
        if len(current_cell_ids) >= 2:
            for axis, new_val, next_state, h_weight in raw_losses:
                next_cells = next_state.active_cell_ids()
                if next_cells == ("citation",):
                    removed = tuple(
                        c for c in current_cell_ids if c != primary_tmpl.citation_cell_id
                    )
                else:
                    next_set = set(next_cells)
                    removed = tuple(c for c in current_cell_ids if c not in next_set)
                if not removed or len(removed) >= len(current_cell_ids):
                    continue
                if protected_cit_cells and any(rc in protected_cit_cells for rc in removed):
                    continue
                if any(
                    rc in pos_gained_hist
                    and (
                        pos_gained_hist[rc][0] == branch_id
                        or (float(time_from_root_ky) - float(pos_gained_hist[rc][1])) < 1.5
                    )
                    for rc in removed
                ):
                    continue
                eroded_overlap = sum(1 for c in removed if c in eroded_set)
                eff_w = h_weight * (1.0 + 3.0 * eroded_overlap)
                eligible_losses.append((axis, new_val, next_state, removed, eff_w))

        # Compute E-I coupled CTMC gain vs. loss hazards (Carling & Cathcart 2021 verbal turnover factor).
        pos_factor = 1.12 if pos is PartOfSpeech.VERB else 0.92
        lambda_gain = (
            float(morphology_config.feature_gain_rate_per_ky)
            * pos_factor
            * math.exp(
                -coupling * (0.95 * metrics.i_score + 0.45 * max(0.0, metrics.e_score - 0.8))
            )
            if (eligible_gains and metrics.num_cells < max_cells)
            else 0.0
        )
        homophonous_flag = 1.0 if metrics.eroded_cell_ids else 0.0
        lambda_loss = (
            float(morphology_config.feature_loss_rate_per_ky)
            * pos_factor
            * (
                1.0
                + 0.70 * coupling * metrics.i_score * max(0.25, metrics.e_score)
                + 0.50 * metrics.e_score
            )
            * (1.0 + 1.6 * homophonous_flag)
            if eligible_losses
            else 0.0
        )

        chosen_op: Literal["gain", "loss", "none"] = "none"
        if forced_operation == "gain":
            chosen_op = "gain" if eligible_gains else "none"
        elif forced_operation == "loss":
            chosen_op = "loss" if eligible_losses else "none"
        elif forced_operation is None:
            lambda_total = lambda_gain + lambda_loss
            if lambda_total > 0.0:
                p_event = 1.0 - math.exp(-lambda_total * eff_dt)
                if float(rng.random()) < p_event:
                    chosen_op = (
                        "gain"
                        if float(rng.random()) < (lambda_gain / lambda_total)
                        else "loss"
                    )

        # --------------------------------------------------------------
        # Operation 1: Paradigm Feature Gain
        # --------------------------------------------------------------
        if chosen_op == "gain":
            g_weights = np.array([item[4] for item in eligible_gains], dtype=np.float64)
            g_weights /= float(np.sum(g_weights))
            axis, new_val, next_state, added_cells, _ = eligible_gains[
                int(rng.choice(len(eligible_gains), p=g_weights))
            ]

            n_before = len(current_cell_ids)
            n_after = (1 + len(added_cells)) if was_one_cell_citation else (n_before + len(added_cells))
            share_across_classes = (
                n_after >= 5
                or current_templates.profile is not MorphologyProfile.FUSIONAL
            )

            existing_classes = current_templates.classes_for_pos(pos)
            used_affixes = {
                c.segments for t in existing_classes for c in t.cells if c.segments
            }

            # Mint primary specs once; optionally mint distinct minor/archaic variants for compact FUSIONAL.
            primary_new_specs: list[ParadigmAffixSpec] = []
            any_grammaticalized = False
            gram_from_etymon_id: str | None = None
            gram_from_concept_id: str | None = None
            gram_source_form: str | None = None
            for cell_id in added_cells:
                _, feats, _ = catalog[cell_id]
                spec, was_gram, d_ety, d_cid, d_src = _mint_affix_spec_for_gain(
                    pos=pos,
                    cell_id=cell_id,
                    features=feats,
                    profile=current_templates.profile,
                    class_id="cls_major",
                    consonants=clean_c,
                    vowels=clean_v,
                    used_affixes=used_affixes,
                    rng=rng,
                    branch_frag=safe_branch,
                    step_order=step_order,
                    grammaticalization_probability=float(
                        morphology_config.grammaticalization_probability
                    ),
                    donor_lexemes=donor_lexemes,
                    priors=priors,
                    eff_tone_map=eff_tone_map,
                    tone_targets_map=tone_targets_map,
                    eff_policy=eff_policy,
                    eff_checked=eff_checked,
                    eff_domain=eff_domain,
                    grammar=grammar,
                )
                primary_new_specs.append(spec)
                if was_gram and not any_grammaticalized:
                    gram_from_etymon_id = d_ety
                    gram_from_concept_id = d_cid
                    gram_source_form = d_src
                any_grammaticalized = any_grammaticalized or was_gram

            updated_pos_classes: list[ParadigmTemplate] = []
            for cls_tmpl in existing_classes:
                base_cells = list(cls_tmpl.cells)
                new_tmpl_cit_id = cls_tmpl.citation_cell_id
                if was_one_cell_citation and len(base_cells) == 1 and base_cells[0].cell_id == "citation":
                    _, cit_feats, _ = catalog[canonical_cit_id]
                    base_cells[0] = base_cells[0].model_copy(
                        update={
                            "cell_id": canonical_cit_id,
                            "features": cit_feats,
                            "is_citation": True,
                            "etymon_id": f"ETY_AFFIX_{pos.value.upper()}_{canonical_cit_id}",
                        }
                    )
                    new_tmpl_cit_id = canonical_cit_id

                if share_across_classes or cls_tmpl.class_id == "cls_major":
                    cls_added_specs = list(primary_new_specs)
                else:
                    cls_added_specs = []
                    for cell_id in added_cells:
                        _, feats, _ = catalog[cell_id]
                        spec_alt, was_gram_alt, _, _, _ = _mint_affix_spec_for_gain(
                            pos=pos,
                            cell_id=cell_id,
                            features=feats,
                            profile=current_templates.profile,
                            class_id=cls_tmpl.class_id,
                            consonants=clean_c,
                            vowels=clean_v,
                            used_affixes=used_affixes,
                            rng=rng,
                            branch_frag=f"{safe_branch}_{cls_tmpl.class_id}",
                            step_order=step_order,
                            grammaticalization_probability=0.0,
                            donor_lexemes=None,
                            priors=priors,
                            eff_tone_map=eff_tone_map,
                            tone_targets_map=tone_targets_map,
                            eff_policy=eff_policy,
                            eff_checked=eff_checked,
                            eff_domain=eff_domain,
                            grammar=grammar,
                        )
                        cls_added_specs.append(spec_alt)
                        any_grammaticalized = any_grammaticalized or was_gram_alt

                updated_pos_classes.append(
                    cls_tmpl.model_copy(
                        update={
                            "citation_cell_id": new_tmpl_cit_id,
                            "cells": tuple(base_cells + cls_added_specs),
                        }
                    )
                )

            new_templates_map = dict(current_templates.templates)
            new_templates_map[pos] = updated_pos_classes[0]
            new_class_map = dict(current_templates.class_templates)
            new_class_map[pos] = tuple(updated_pos_classes)
            new_gained_map = {
                p: dict(h) for p, h in current_templates.gained_cell_history.items()
            }
            pos_gained_now = new_gained_map.setdefault(pos, {})
            for gc in added_cells:
                pos_gained_now[gc] = (branch_id, float(time_from_root_ky))
            tmpl_upd: dict[str, Any] = {
                "templates": new_templates_map,
                "class_templates": new_class_map,
                "gained_cell_history": new_gained_map,
            }
            if pos is PartOfSpeech.NOUN:
                tmpl_upd["noun_features"] = next_state
            else:
                tmpl_upd["verb_features"] = next_state
            prev_templates = current_templates
            current_templates = current_templates.model_copy(update=tmpl_upd)

            event_id = f"EVT_PFE_GAIN_{safe_branch}_{step_order}_{pos.value.upper()}"
            pos_affected_cids: list[str] = []
            pos_affected_fids: list[str] = []
            added_set = set(added_cells)

            for cid in sorted(updated_lex):
                entry = updated_lex[cid]
                if entry.pos is not pos or entry.paradigm is None:
                    continue
                old_par = entry.paradigm
                old_cls_tmpl = prev_templates.for_pos_and_class(pos, old_par.class_id)
                new_cls_tmpl = current_templates.for_pos_and_class(pos, old_par.class_id)
                stem_form = _extract_stem_form_from_paradigm(old_par, old_cls_tmpl)
                if stem_form is None:
                    continue

                old_cit_cell = next(
                    (c for c in old_par.cells if c.cell_id == old_par.citation_cell_id),
                    old_par.cells[0],
                )
                old_cit_form = old_cit_cell.form

                kept_cells: list[ParadigmCell] = []
                new_cit_cell_id = old_par.citation_cell_id
                if (
                    was_one_cell_citation
                    and len(old_par.cells) == 1
                    and old_par.cells[0].cell_id == "citation"
                ):
                    _, cit_feats, _ = catalog[canonical_cit_id]
                    retagged_form = old_cit_form.model_copy(update={"cell_id": canonical_cit_id})
                    kept_cells.append(
                        old_cit_cell.model_copy(
                            update={
                                "cell_id": canonical_cit_id,
                                "features": cit_feats,
                                "is_citation": True,
                                "form": retagged_form,
                            }
                        )
                    )
                    new_cit_cell_id = canonical_cit_id
                else:
                    kept_cells.extend(old_par.cells)

                existing_cids_in_par = {c.cell_id for c in kept_cells}
                gain_prefix = (
                    f"F_{sanitize_id_fragment(old_cit_form.variety_id)}_"
                    f"{sanitize_id_fragment(cid)}_fg{step_order}"
                )
                appended_any = False
                for cell_spec in new_cls_tmpl.cells:
                    if cell_spec.cell_id not in added_set or cell_spec.cell_id in existing_cids_in_par:
                        continue
                    new_cell = _inflect_single_cell_spec(
                        stem_form,
                        cell_spec,
                        target_variety=old_par.variety_id,
                        target_concept=cid,
                        base_prefix=gain_prefix,
                        available_vowels=clean_v,
                        eff_policy=eff_policy,
                        eff_tone_map=eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        eff_checked=eff_checked,
                        tone_domain=eff_domain,
                        grammar=grammar,
                        syllabify_fn=evol_syllabify,
                    )
                    kept_cells.append(new_cell)
                    existing_cids_in_par.add(new_cell.cell_id)
                    pos_affected_fids.append(new_cell.form.form_id)
                    appended_any = True
                    pfe_gram_suffix = (
                        f":gram_from={gram_from_etymon_id}"
                        if (any_grammaticalized and gram_from_etymon_id)
                        else ""
                    )
                    all_edges.append(
                        DerivationEdge(
                            edge_id=f"E_{safe_branch}_{step_order}_PFE_{edge_counter}",
                            branch_id=branch_id,
                            event_id=event_id,
                            tag=EdgeTag.AFFIX,
                            source_form_id=old_cit_form.form_id,
                            target_form_id=new_cell.form.form_id,
                            source_slot_ids=tuple(s.slot_id for s in old_cit_form.slots),
                            target_slot_ids=tuple(s.slot_id for s in new_cell.form.slots),
                            note=f"paradigm_feature_gain:{axis}:{new_val}:{cell_spec.cell_id}:{cell_spec.etymon_id}{pfe_gram_suffix}",
                        )
                    )
                    edge_counter += 1

                if appended_any:
                    new_par = old_par.model_copy(
                        update={
                            "citation_cell_id": new_cit_cell_id,
                            "cells": tuple(kept_cells),
                        }
                    )
                    cit_cell_now = next(
                        c for c in new_par.cells if c.cell_id == new_par.citation_cell_id
                    )
                    updated_lex[cid] = entry.model_copy(
                        update={
                            "paradigm": new_par,
                            "citation_forms": (cit_cell_now.form,) + entry.citation_forms[1:],
                        }
                    )
                    pos_affected_cids.append(cid)

            _record_cids(pos_affected_cids)
            metrics_after = compute_pos_ei_complexity(updated_lex, current_templates, pos)
            gain_details: dict[str, str | int | float | bool | None] = {
                "operation": "paradigm_feature_gain",
                "pos": pos.value,
                "feature_axis": axis,
                "new_value": new_val,
                "added_cells": ",".join(added_cells),
                "cells_before": n_before,
                "cells_after": metrics_after.num_cells,
                "e_score": round(metrics_after.e_score, 3),
                "i_score": round(metrics_after.i_score, 3),
                "grammaticalized": any_grammaticalized,
                "shared_across_classes": share_across_classes,
                "affected_count": len(pos_affected_cids),
            }
            if any_grammaticalized:
                gain_details["grammaticalized_from_etymon_id"] = gram_from_etymon_id
                gain_details["grammaticalized_from_concept_id"] = gram_from_concept_id
                gain_details["grammaticalized_source_form"] = gram_source_form
            all_events.append(
                SimulationEventTruth(
                    event_id=event_id,
                    branch_id=branch_id,
                    step_order=step_order,
                    time_from_root_ky=time_from_root_ky,
                    event_kind="morphology",
                    affected_concept_ids=tuple(pos_affected_cids),
                    affected_form_ids=tuple(pos_affected_fids),
                    details=gain_details,
                )
            )

        # --------------------------------------------------------------
        # Operation 2: Paradigm Feature Loss / Syncretism
        # --------------------------------------------------------------
        elif chosen_op == "loss":
            l_weights = np.array([item[4] for item in eligible_losses], dtype=np.float64)
            l_weights /= float(np.sum(l_weights))
            axis, new_val, next_state, removed_cells, _ = eligible_losses[
                int(rng.choice(len(eligible_losses), p=l_weights))
            ]

            n_before = len(current_cell_ids)
            removed_set = set(removed_cells)

            updated_pos_classes = []
            for cls_tmpl in current_templates.classes_for_pos(pos):
                kept_specs = [c for c in cls_tmpl.cells if c.cell_id not in removed_set]
                if not kept_specs:
                    kept_specs = [cls_tmpl.cells[0]]
                new_tmpl_cit_id = cls_tmpl.citation_cell_id
                if new_tmpl_cit_id in removed_set or not any(
                    c.cell_id == new_tmpl_cit_id for c in kept_specs
                ):
                    new_tmpl_cit_id = kept_specs[0].cell_id
                synced_specs = tuple(
                    c.model_copy(update={"is_citation": c.cell_id == new_tmpl_cit_id})
                    for c in kept_specs
                )
                updated_pos_classes.append(
                    cls_tmpl.model_copy(
                        update={
                            "citation_cell_id": new_tmpl_cit_id,
                            "cells": synced_specs,
                        }
                    )
                )

            new_templates_map = dict(current_templates.templates)
            new_templates_map[pos] = updated_pos_classes[0]
            new_class_map = dict(current_templates.class_templates)
            new_class_map[pos] = tuple(updated_pos_classes)
            new_retired_map = dict(current_templates.retired_cells)
            prev_retired = list(new_retired_map.get(pos, ()))
            for rc in removed_cells:
                if rc not in prev_retired:
                    prev_retired.append(rc)
            new_retired_map[pos] = tuple(prev_retired)

            tmpl_upd = {
                "templates": new_templates_map,
                "class_templates": new_class_map,
                "retired_cells": new_retired_map,
            }
            if pos is PartOfSpeech.NOUN:
                tmpl_upd["noun_features"] = next_state
            else:
                tmpl_upd["verb_features"] = next_state
            current_templates = current_templates.model_copy(update=tmpl_upd)

            event_id = f"EVT_PFE_LOSS_{safe_branch}_{step_order}_{pos.value.upper()}"
            pos_affected_cids = []
            pos_affected_fids = []
            cit_shifted_count = 0

            for cid in sorted(updated_lex):
                entry = updated_lex[cid]
                if entry.pos is not pos or entry.paradigm is None:
                    continue
                old_par = entry.paradigm
                if not any(c.cell_id in removed_set for c in old_par.cells):
                    continue
                old_cit_cell = next(
                    (c for c in old_par.cells if c.cell_id == old_par.citation_cell_id),
                    old_par.cells[0],
                )
                kept_cells_list = [c for c in old_par.cells if c.cell_id not in removed_set]
                if not kept_cells_list:
                    kept_cells_list = [old_cit_cell]

                cls_tmpl_now = current_templates.for_pos_and_class(pos, old_par.class_id)
                cit_was_dropped = old_par.citation_cell_id in removed_set or not any(
                    c.cell_id == old_par.citation_cell_id for c in kept_cells_list
                )
                if cit_was_dropped:
                    new_cit_id = (
                        cls_tmpl_now.citation_cell_id
                        if any(c.cell_id == cls_tmpl_now.citation_cell_id for c in kept_cells_list)
                        else kept_cells_list[0].cell_id
                    )
                    synced_cells = tuple(
                        c.model_copy(update={"is_citation": c.cell_id == new_cit_id})
                        for c in kept_cells_list
                    )
                    new_cit_cell = next(c for c in synced_cells if c.cell_id == new_cit_id)
                    new_par = old_par.model_copy(
                        update={"citation_cell_id": new_cit_id, "cells": synced_cells}
                    )
                    updated_lex[cid] = entry.model_copy(
                        update={
                            "paradigm": new_par,
                            "citation_forms": (new_cit_cell.form,) + entry.citation_forms[1:],
                        }
                    )
                    if new_cit_id != old_par.citation_cell_id and new_cit_cell.form.form_id != old_cit_cell.form.form_id:
                        pos_affected_fids.append(new_cit_cell.form.form_id)
                        all_edges.append(
                            DerivationEdge(
                                edge_id=f"E_{safe_branch}_{step_order}_PFE_{edge_counter}",
                                branch_id=branch_id,
                                event_id=event_id,
                                tag=EdgeTag.CITATION_SHIFT,
                                source_form_id=old_cit_cell.form.form_id,
                                target_form_id=new_cit_cell.form.form_id,
                                source_slot_ids=tuple(s.slot_id for s in old_cit_cell.form.slots),
                                target_slot_ids=tuple(s.slot_id for s in new_cit_cell.form.slots),
                                note=(
                                    f"paradigm_feature_loss:{axis}:{new_val}:"
                                    f"citation_shift:{old_par.citation_cell_id}->{new_cit_id}"
                                ),
                            )
                        )
                        edge_counter += 1
                        cit_shifted_count += 1
                else:
                    new_par = old_par.model_copy(update={"cells": tuple(kept_cells_list)})
                    updated_lex[cid] = entry.model_copy(update={"paradigm": new_par})
                pos_affected_cids.append(cid)

            _record_cids(pos_affected_cids)
            metrics_after = compute_pos_ei_complexity(updated_lex, current_templates, pos)
            all_events.append(
                SimulationEventTruth(
                    event_id=event_id,
                    branch_id=branch_id,
                    step_order=step_order,
                    time_from_root_ky=time_from_root_ky,
                    event_kind="morphology",
                    affected_concept_ids=tuple(pos_affected_cids),
                    affected_form_ids=tuple(pos_affected_fids),
                    details={
                        "operation": "paradigm_feature_loss",
                        "pos": pos.value,
                        "feature_axis": axis,
                        "new_value": new_val,
                        "removed_cells": ",".join(removed_cells),
                        "cells_before": n_before,
                        "cells_after": metrics_after.num_cells,
                        "e_score": round(metrics_after.e_score, 3),
                        "i_score": round(metrics_after.i_score, 3),
                        "homophonous_triggered": bool(removed_set & eroded_set),
                        "citation_shifts_count": cit_shifted_count,
                        "affected_count": len(pos_affected_cids),
                    },
                )
            )

        # --------------------------------------------------------------
        # Operation 3: Low-E Compact Class Split (2..4 cells, < 3 classes, i_score < 0.65)
        # --------------------------------------------------------------
        post_metrics = (
            metrics
            if chosen_op == "none"
            else compute_pos_ei_complexity(updated_lex, current_templates, pos)
        )
        can_split = (
            2 <= post_metrics.num_cells <= 4
            and len(current_templates.classes_for_pos(pos)) < 3
            and post_metrics.i_score < 0.65
        )
        should_split = False
        if can_split:
            if forced_operation == "split":
                should_split = True
            elif forced_operation is None:
                lambda_split = 0.28 * math.exp(-1.5 * post_metrics.e_score)
                p_split = 1.0 - math.exp(-lambda_split * eff_dt)
                should_split = float(rng.random()) < p_split

        if should_split:
            (
                updated_lex,
                current_templates,
                split_edges,
                split_events,
                split_cids,
                edge_counter,
            ) = _apply_compact_class_split(
                pos=pos,
                lexemes=updated_lex,
                templates=current_templates,
                consonants=clean_c,
                vowels=clean_v,
                branch_id=branch_id,
                safe_branch=safe_branch,
                step_order=step_order,
                time_from_root_ky=time_from_root_ky,
                rng=rng,
                priors=priors,
                concept_profiles=concept_profiles,
                eff_tone_map=eff_tone_map,
                tone_targets_map=tone_targets_map,
                eff_policy=eff_policy,
                eff_checked=eff_checked,
                eff_domain=eff_domain,
                grammar=grammar,
                syllabify_fn=evol_syllabify,
                edge_counter_start=edge_counter,
            )
            all_edges.extend(split_edges)
            all_events.extend(split_events)
            _record_cids(split_cids)

    return ParadigmFeatureEvolutionResult(
        lexemes=updated_lex,
        templates=current_templates,
        edges=tuple(all_edges),
        events=tuple(all_events),
        affected_concept_ids=tuple(affected_cids),
    )


def synchronize_lexicon_paradigms_to_templates(
    lexemes: Mapping[str, LexemeEntry],
    templates: ParadigmTemplateSet,
    *,
    available_vowels: Sequence[str] | None = None,
    tone_realization_map: Mapping[str, str] | None = None,
    tone_targets_map: Mapping[str, tuple[ToneLevelVal, ...]] | None = None,
    checked_tone_categories: Sequence[str] = (),
    tone_domain: ToneDomain | None = None,
    inventory: Any | None = None,
    grammar: SyllabificationGrammar | None = None,
    syllabify_fn: SyllabifyFn | None = None,
) -> dict[str, LexemeEntry]:
    """Align a secondary lexicon (e.g. ``latent_pool``) to updated ``templates`` without emitting edges.

    Preserves existing cells and stem allomorphy while dropping retired cells and appending
    newly gained cells for ``NOUN`` and ``VERB`` entries.
    """
    eff_policy = templates.affix_tone_policy
    eff_tone_map = tone_realization_map
    if eff_tone_map is None and inventory is not None and getattr(inventory, "is_tonal", False):
        eff_tone_map = getattr(inventory, "tone_realization_map", None) or None
    eff_checked = tuple(checked_tone_categories)
    if not eff_checked and inventory is not None:
        eff_checked = tuple(getattr(inventory, "checked_tone_categories", ()) or ())
    eff_domain = tone_domain
    if eff_domain is None and inventory is not None:
        eff_domain = getattr(inventory, "tone_domain", None)
    eff_vowels = (
        tuple(available_vowels)
        if available_vowels is not None
        else (tuple(getattr(inventory, "vowels", ()) or ()) if inventory is not None else None)
    )
    sync_syllabify = syllabify_fn if syllabify_fn is not None else syllabify_word

    updated: dict[str, LexemeEntry] = {}
    for cid, entry in lexemes.items():
        if entry.paradigm is None or entry.pos not in templates.templates:
            updated[cid] = entry
            continue
        par = entry.paradigm
        cls_tmpl = templates.for_pos_and_class(entry.pos, par.class_id)
        target_ids = tuple(c.cell_id for c in cls_tmpl.cells)
        target_set = set(target_ids)
        cur_ids = tuple(c.cell_id for c in par.cells)
        if cur_ids == target_ids:
            updated[cid] = entry
            continue

        canonical_cit_id = cls_tmpl.citation_cell_id
        by_id = {c.cell_id: c for c in par.cells}
        if cur_ids == ("citation",) and canonical_cit_id != "citation":
            cit_spec = next(c for c in cls_tmpl.cells if c.cell_id == canonical_cit_id)
            old_c = par.cells[0]
            by_id = {
                canonical_cit_id: old_c.model_copy(
                    update={
                        "cell_id": canonical_cit_id,
                        "features": cit_spec.features,
                        "is_citation": True,
                        "form": old_c.form.model_copy(update={"cell_id": canonical_cit_id}),
                    }
                )
            }

        stem_form = _extract_stem_form_from_paradigm(par, cls_tmpl)
        new_cells: list[ParadigmCell] = []
        prefix = f"F_{sanitize_id_fragment(par.variety_id)}_{sanitize_id_fragment(cid)}_sync"
        for spec in cls_tmpl.cells:
            if spec.cell_id in by_id:
                new_cells.append(by_id[spec.cell_id])
            elif stem_form is not None:
                new_cells.append(
                    _inflect_single_cell_spec(
                        stem_form,
                        spec,
                        target_variety=par.variety_id,
                        target_concept=cid,
                        base_prefix=prefix,
                        available_vowels=eff_vowels,
                        eff_policy=eff_policy,
                        eff_tone_map=eff_tone_map,
                        tone_targets_map=tone_targets_map,
                        eff_checked=eff_checked,
                        tone_domain=eff_domain,
                        grammar=grammar,
                        syllabify_fn=sync_syllabify,
                    )
                )
        if not new_cells:
            updated[cid] = entry
            continue

        new_cit_id = (
            par.citation_cell_id
            if par.citation_cell_id in target_set and any(c.cell_id == par.citation_cell_id for c in new_cells)
            else canonical_cit_id
        )
        if not any(c.cell_id == new_cit_id for c in new_cells):
            new_cit_id = new_cells[0].cell_id
        synced_cells = tuple(
            c.model_copy(update={"is_citation": c.cell_id == new_cit_id}) for c in new_cells
        )
        new_par = par.model_copy(update={"citation_cell_id": new_cit_id, "cells": synced_cells})
        cit_cell = next(c for c in new_par.cells if c.cell_id == new_cit_id)
        updated[cid] = entry.model_copy(
            update={
                "paradigm": new_par,
                "citation_forms": (cit_cell.form,) + entry.citation_forms[1:],
            }
        )
    return updated


__all__ = [
    "ADJECTIVE_CELL_SPECS",
    "FUNCTION_CELL_SPECS",
    "NOUN_CELL_SPECS",
    "NOUN_FEATURE_CATALOG",
    "VERB_CELL_SPECS",
    "VERB_FEATURE_CATALOG",
    "NounFeatureState",
    "ParadigmAffixSpec",
    "ParadigmEvolutionResult",
    "ParadigmFeatureEvolutionResult",
    "ParadigmTemplate",
    "ParadigmTemplateSet",
    "PosComplexityMetrics",
    "VerbFeatureState",
    "adapt_paradigm_templates_to_inventory",
    "apply_analogical_leveling",
    "apply_citation_cell_shift",
    "apply_paradigm_feature_evolution",
    "build_paradigm_templates",
    "compute_cell_count_analogy_multiplier",
    "compute_pos_ei_complexity",
    "evolve_paradigm_templates_by_rule",
    "inflect_stem",
    "initialize_paradigms",
    "leveling_resistance_multiplier",
    "repair_form_phonotactic_violations",
    "resolve_policy_affix_tone",
    "resolve_seam_hiatus",
    "sync_paradigm_templates_to_modal_live_affixes",
    "synchronize_lexicon_paradigms_to_templates",
]
