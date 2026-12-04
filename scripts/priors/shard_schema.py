#!/usr/bin/env python3
"""Strict Pydantic v2 schema, heuristic prefill, and validator for Step B diachronic shards.

Usage:
    python scripts/priors/shard_schema.py prefill <shard_XX.json> <out_XX.json>
    python scripts/priors/shard_schema.py validate <shard_XX.json> <out_XX.json>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from conlang_cognate_generation.schemas.common import NonEmptyStr, NonNegInt, RuleFamily

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY_TABLES_PATH = REPO_ROOT / ".cache" / "diachronica_shards" / "inventory_tables.json"

TABLE_ID_RE = re.compile(r"^TBL_\d+$")
ALGEBRAIC_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z])[VCXNSsxhtd]\d+(?!\d)|(?:^|[\s{,])_[0-9]+")

ConditioningKind = Literal[
    "unconditioned",
    "segmental_context",
    "syllable_position",
    "prosodic_stress_tone",
    "morphological_boundary",
    "lexical_sporadic",
]

ProseSideCondition = Literal[
    "unstressed",
    "stressed",
    "word_initial",
    "word_final",
    "intervocalic",
    "syllable_coda",
    "syllable_onset",
    "open_syllable",
    "closed_syllable",
    "long_vowel",
    "short_vowel",
    "nasal_env",
    "front_vowel_env",
    "back_vowel_env",
    "tonal_trigger",
    "sporadic_or_dialectal",
]


def _coerce_rule_family(value: Any) -> RuleFamily:
    """Validate RuleFamily strictly from an enum instance or exact string value."""
    if isinstance(value, RuleFamily):
        return value
    if isinstance(value, str):
        return RuleFamily(value)
    raise ValueError(f"rule_family must be a RuleFamily or str, got {type(value).__name__}")


StrictRuleFamily = Annotated[RuleFamily, BeforeValidator(_coerce_rule_family)]
TableIdStr = Annotated[str, StringConstraints(strip_whitespace=True, pattern=TABLE_ID_RE.pattern)]


class _StrictSchemaModel(BaseModel):
    """Closed, strict, frozen Pydantic v2 base model forbidding all extra/IPA fields."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )


class CascadeAnnotation(_StrictSchemaModel):
    """Metadata for a diachronic cascade (ancestor -> daughter sound-change chain)."""

    cascade_id: NonEmptyStr
    macro_family: NonEmptyStr
    subfamily_path: list[NonEmptyStr] = Field(min_length=1)
    ancestor_stage: NonEmptyStr
    daughter_stage: NonEmptyStr
    bound_inventory_table_ids: list[TableIdStr]
    is_benchmark_holdout_clade: bool
    local_macro_overrides: dict[NonEmptyStr, NonEmptyStr]

    @field_validator("bound_inventory_table_ids")
    @classmethod
    def _no_duplicate_table_ids(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError(f"Duplicate table_ids in bound_inventory_table_ids: {value}")
        return value


class RuleAnnotation(_StrictSchemaModel):
    """Structural annotation for a single sound-change rule keyed by exact rule_id."""

    rule_id: NonEmptyStr
    cascade_id: NonEmptyStr
    step_order: NonNegInt
    rule_family: StrictRuleFamily
    conditioning_kind: ConditioningKind
    prose_side_conditions: list[ProseSideCondition]
    has_algebraic_placeholder: bool

    @field_validator("prose_side_conditions")
    @classmethod
    def _no_duplicate_side_conditions(cls, value: list[ProseSideCondition]) -> list[ProseSideCondition]:
        if len(value) != len(set(value)):
            raise ValueError(f"Duplicate entries in prose_side_conditions: {value}")
        return value


class ShardExtractionOutput(_StrictSchemaModel):
    """Complete Step B structural extraction output for one Index Diachronica shard."""

    shard_id: NonEmptyStr
    cascades: list[CascadeAnnotation]
    rule_annotations: list[RuleAnnotation]

    @model_validator(mode="after")
    def _check_internal_integrity(self) -> ShardExtractionOutput:
        cascade_ids = [c.cascade_id for c in self.cascades]
        if len(cascade_ids) != len(set(cascade_ids)):
            dups = sorted({cid for cid in cascade_ids if cascade_ids.count(cid) > 1})
            raise ValueError(f"Duplicate cascade_id(s): {dups}")

        valid_cascades = set(cascade_ids)
        missing_cascades = sorted({r.cascade_id for r in self.rule_annotations if r.cascade_id not in valid_cascades})
        if missing_cascades:
            raise ValueError(f"rule_annotations reference unknown cascade_id(s): {missing_cascades}")

        rule_ids = [r.rule_id for r in self.rule_annotations]
        if len(rule_ids) != len(set(rule_ids)):
            dups = sorted({rid for rid in rule_ids if rule_ids.count(rid) > 1})
            raise ValueError(f"Duplicate rule_id(s): {dups}")
        return self


# ---------------------------------------------------------------------------
# Heuristic Prefill Helpers
# ---------------------------------------------------------------------------

_VOWEL_CHARS = frozenset("ieɛæaɑɒɔouyøœɨəɪʊʌɯɤɜɐVEBM")
_PALATAL_TARGETS = frozenset("ʃʒɕʑɲʎcɟj")
_PALATAL_DIGRAPHS = ("tʃ", "dʒ", "tɕ", "dʑ", "tʃʼ", "ts")
_VELAR_ALVEOLAR_SOURCES = frozenset("kgtdszncq")
_LENITION_SONORANTS = frozenset("βvðɣfɸθxɾrɦhʔwjl")
_STOP_OBSTRUENTS = frozenset("pbtdkgcɟqʔ")
_TONE_KEYWORDS = ("tone", "tonal", "tonogenesis", "pitch", "register", "high tone", "low tone")

_HOLDOUT_IE_KEYWORDS = (
    "indo-european",
    "romance",
    "latin",
    "italian",
    "french",
    "spanish",
    "portuguese",
    "catalan",
    "romanian",
    "english",
    "dutch",
    "greek",
    "scots",
    "old norse",
    "faroese",
    "slavic",
)


def _parse_stages(section_path: list[str]) -> tuple[str, str]:
    """Heuristically split the terminal section heading into (ancestor_stage, daughter_stage)."""
    leaf = section_path[-1].strip()
    for sep in (" to ", " vs. ", " → ", " -> "):
        if sep in leaf:
            left, right = leaf.split(sep, 1)
            left = re.sub(r"^Development of\s+", "", left).strip()
            if left and right.strip():
                return left, right.strip()
    ancestor = section_path[-2].strip() if len(section_path) >= 2 else section_path[0].strip()
    return ancestor, leaf


def _is_holdout_clade(section_path: list[str]) -> bool:
    """Return True when section_path falls within IE, Romance, Polynesian, or Burmish/Lolo-Burmese."""
    joined = " / ".join(section_path).lower()
    if any(kw in joined for kw in _HOLDOUT_IE_KEYWORDS):
        return True
    if re.search(r"\b(burmish|lolo-burmese|loloish)\b", joined):
        return True
    if re.search(r"\b(?<!malayo-)polynesian\b", joined):
        return True
    return False


def _local_macro_overrides(section_path: list[str]) -> dict[str, str]:
    """Return section-specific cover-symbol overrides (e.g. Khoisan Q -> click)."""
    joined = " / ".join(section_path).lower()
    if "khoisan" in joined:
        return {"Q": "click"}
    return {}


def _common_prefix_len(a: list[str], b: list[str]) -> int:
    count = 0
    for xa, xb in zip(a, b):
        if xa != xb:
            break
        count += 1
    return count


def _bind_nearest_tables(
    section_path: list[str],
    min_tex_line: int,
    tables_in_scope: list[dict[str, Any]],
) -> list[str]:
    """Bind the nearest preceding phoneme_inventory table cluster (supports adjacent C+V blocks)."""
    macro = section_path[0] if section_path else ""
    candidates = [
        t
        for t in tables_in_scope
        if t.get("table_kind") == "phoneme_inventory"
        and (not t.get("section_path") or t["section_path"][0] == macro)
    ]
    if not candidates:
        candidates = [
            t
            for t in tables_in_scope
            if not t.get("section_path") or t["section_path"][0] == macro
        ]
    if not candidates:
        return []

    preceding = [t for t in candidates if t["tex_line_start"] <= min_tex_line]
    pool = preceding if preceding else candidates

    best_prefix = max(_common_prefix_len(section_path, t.get("section_path", [])) for t in pool)
    prefix_matched = [
        t for t in pool if _common_prefix_len(section_path, t.get("section_path", [])) == best_prefix
    ]

    if preceding:
        anchor = max(prefix_matched, key=lambda t: t["tex_line_end"])
    else:
        anchor = min(prefix_matched, key=lambda t: t["tex_line_start"])

    # Group adjacent tables (e.g., consonant block + vowel block separated by <= 15 TeX lines)
    cluster = [
        t
        for t in prefix_matched
        if t.get("section_path") == anchor.get("section_path")
        and abs(t["tex_line_start"] - anchor["tex_line_start"]) <= 15
    ]
    cluster.sort(key=lambda t: t["tex_line_start"])
    return [t["table_id"] for t in cluster]


def _extract_prose_side_conditions(rule_text: str, contexts: list[str]) -> list[ProseSideCondition]:
    """Heuristically extract canonical prose_side_conditions from rule text and contexts."""
    combined = f"{rule_text} {' '.join(contexts)}"
    lower = combined.lower()
    found: list[ProseSideCondition] = []

    def add(cond: ProseSideCondition) -> None:
        if cond not in found:
            found.append(cond)

    if "unstressed" in lower:
        add("unstressed")
    elif re.search(r"\bstressed\b", lower) or '"' in combined or "ˈ" in combined:
        add("stressed")

    if "#_" in combined or re.search(r"\b(word[- ]initial|initially)\b", lower):
        add("word_initial")
    if "_#" in combined or "_$#" in combined or re.search(r"\b(word[- ]final|finally)\b", lower):
        add("word_final")
    if "V_V" in combined or "intervocalic" in lower:
        add("intervocalic")
    if "coda" in lower or "_$" in combined or "_%" in combined or "_{C,#}" in combined:
        add("syllable_coda")
    if "onset" in lower or "$_" in combined or "%_" in combined:
        add("syllable_onset")
    if "open syllable" in lower:
        add("open_syllable")
    if "closed syllable" in lower:
        add("closed_syllable")
    if "ː" in combined or re.search(r"\blong\b", lower):
        add("long_vowel")
    if re.search(r"\bshort\b", lower):
        add("short_vowel")
    if "[+nas]" in combined or "nasal" in lower or re.search(r"[_/](?:N|m|n|ŋ|ɲ)", combined):
        add("nasal_env")
    if re.search(r"(?:_E|E_|_[iɪeɛyø]|front vowel)", combined):
        add("front_vowel_env")
    if re.search(r"(?:_B|B_|_[uʊoɔɑɒ]|back vowel)", combined):
        add("back_vowel_env")
    if any(kw in lower for kw in _TONE_KEYWORDS) or re.search(r"[˥˦˧˨˩]", combined):
        add("tonal_trigger")
    if re.search(r"\b(sporadic\w*|dialect\w*|irregular\w*|sometimes|occasionally)\b", lower):
        add("sporadic_or_dialectal")

    return found


def _infer_conditioning_kind(
    rule_text: str,
    contexts: list[str],
    side_conditions: list[ProseSideCondition],
) -> ConditioningKind:
    """Heuristically determine conditioning_kind from context and prose side conditions."""
    combined = f"{rule_text} {' '.join(contexts)}"
    has_context = any(bool(c.strip()) for c in contexts) or " / " in rule_text

    if "sporadic_or_dialectal" in side_conditions and not has_context:
        return "lexical_sporadic"
    if "$" in combined or re.search(r"\b(morph\w*|stem|affix|suffix|prefix)\b", combined, re.I):
        return "morphological_boundary"
    if any(c in side_conditions for c in ("unstressed", "stressed", "tonal_trigger")):
        return "prosodic_stress_tone"
    if any(
        c in side_conditions
        for c in ("word_initial", "word_final", "syllable_coda", "syllable_onset", "open_syllable", "closed_syllable")
    ) or "#" in combined or "%" in combined or re.search(r"\b(medially|initially|finally)\b", combined, re.I):
        return "syllable_position"
    if has_context or any(
        c in side_conditions for c in ("intervocalic", "long_vowel", "short_vowel", "nasal_env", "front_vowel_env", "back_vowel_env")
    ):
        return "segmental_context"
    if "sporadic_or_dialectal" in side_conditions:
        return "lexical_sporadic"
    return "unconditioned"


def _is_vowel_token(tok: str) -> bool:
    stripped = re.sub(r"[ː̃ˈˌ\d|(){}\[\]+-]", "", tok)
    return bool(stripped) and all(ch in _VOWEL_CHARS for ch in stripped)


def _infer_rule_family(
    rule_text: str,
    atomic_rows: list[dict[str, Any]],
    side_conditions: list[ProseSideCondition],
) -> RuleFamily:
    """Heuristically classify a sound-change rule into one of the 8 RuleFamily categories."""
    lower = rule_text.lower()
    froms = [r.get("from", "") for r in atomic_rows]
    tos = [r.get("to", "") for r in atomic_rows]
    contexts = [r.get("context", "") for r in atomic_rows]

    if "tonal_trigger" in side_conditions or any(kw in lower for kw in _TONE_KEYWORDS):
        return RuleFamily.PROSODY_TONOGENESIS

    if any(t == "∅" or f == "∅" for f, t in zip(froms, tos)) or "∅" in rule_text:
        return RuleFamily.DELETION_EPENTHESIS

    # Merger or split: multiple inputs -> single output, or single input -> multiple outputs
    unique_froms = {f for f in froms if f}
    unique_tos = {t for t in tos if t}
    if any("|" in f for f in froms) and len(unique_tos) == 1:
        return RuleFamily.MERGER_SPLIT
    if len(unique_froms) > 1 and len(unique_tos) == 1:
        return RuleFamily.MERGER_SPLIT
    if len(unique_froms) == 1 and len(unique_tos) > 1:
        return RuleFamily.MERGER_SPLIT

    from_joined = " ".join(froms)
    to_joined = " ".join(tos)
    ctx_joined = " ".join(contexts)

    # Palatalization: velar/alveolar -> palatal/affricate, especially near front vowel or j
    has_palatal_out = any(dg in to_joined for dg in _PALATAL_DIGRAPHS) or any(
        ch in _PALATAL_TARGETS for ch in to_joined
    )
    has_nonpalatal_in = any(ch in _VELAR_ALVEOLAR_SOURCES for ch in from_joined)
    if has_palatal_out and has_nonpalatal_in and (
        "front_vowel_env" in side_conditions or "j" in ctx_joined or "palatal" in lower
    ):
        return RuleFamily.PALATALIZATION

    # Vowel shifts
    if froms and tos and all(_is_vowel_token(f) for f in froms) and all(_is_vowel_token(t) for t in tos):
        return RuleFamily.VOWEL_SHIFT

    # Palatalization without explicit context
    if has_palatal_out and has_nonpalatal_in:
        return RuleFamily.PALATALIZATION

    # Assimilation / nasalization / harmony / umlaut
    if "nasal_env" in side_conditions or "[+nas]" in rule_text or "assim" in lower or "umlaut" in lower:
        return RuleFamily.ASSIMILATION

    # Lenition vs Fortition
    if any(ch in _STOP_OBSTRUENTS for ch in from_joined) and any(ch in _LENITION_SONORANTS for ch in to_joined):
        return RuleFamily.LENITION
    if any(ch in _LENITION_SONORANTS for ch in from_joined) and any(ch in _STOP_OBSTRUENTS for ch in to_joined):
        return RuleFamily.FORTITION
    if "ː" in from_joined and "ː" not in to_joined:
        return RuleFamily.LENITION
    if "ː" in to_joined and "ː" not in from_joined:
        return RuleFamily.FORTITION
    if "[-voiced]" in rule_text or "devoic" in lower:
        return RuleFamily.FORTITION
    if "[+voiced]" in rule_text or "voic" in lower:
        return RuleFamily.LENITION

    if any(c.strip() for c in contexts):
        return RuleFamily.ASSIMILATION
    return RuleFamily.LENITION


def _has_algebraic_placeholder(rule_text: str, atomic_rows: list[dict[str, Any]]) -> bool:
    """Detect algebraic placeholder tokens such as s1, s2, V1, C1 where segment identity is indeterminate."""
    if ALGEBRAIC_PLACEHOLDER_RE.search(rule_text):
        return True
    for row in atomic_rows:
        for field in ("from", "to", "context"):
            if ALGEBRAIC_PLACEHOLDER_RE.search(row.get(field, "")):
                return True
    return False


def build_prefill(shard_data: dict[str, Any], tables_in_scope: list[dict[str, Any]] | None = None) -> ShardExtractionOutput:
    """Generate a deterministic, schema-valid heuristic draft ShardExtractionOutput for a shard."""
    shard_id = shard_data["shard_id"]
    shard_tag = shard_id.replace("shard_", "")
    tables = tables_in_scope if tables_in_scope is not None else shard_data.get("tables_in_scope", [])

    # Group rules by section_path while preserving document order
    path_order: list[tuple[str, ...]] = []
    rules_by_path: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for rule in shard_data["rules"]:
        sp = tuple(rule["section_path"])
        if sp not in rules_by_path:
            path_order.append(sp)
            rules_by_path[sp] = []
        rules_by_path[sp].append(rule)

    cascades: list[CascadeAnnotation] = []
    cascade_id_by_path: dict[tuple[str, ...], str] = {}
    for idx, sp in enumerate(path_order, 1):
        cascade_id = f"CASC_{shard_tag}_{idx:03d}"
        cascade_id_by_path[sp] = cascade_id
        sp_list = list(sp)
        ancestor, daughter = _parse_stages(sp_list)
        min_line = min(r["tex_line"] for r in rules_by_path[sp])
        bound_tables = _bind_nearest_tables(sp_list, min_line, tables)
        cascades.append(
            CascadeAnnotation(
                cascade_id=cascade_id,
                macro_family=sp_list[0],
                subfamily_path=sp_list,
                ancestor_stage=ancestor,
                daughter_stage=daughter,
                bound_inventory_table_ids=bound_tables,
                is_benchmark_holdout_clade=_is_holdout_clade(sp_list),
                local_macro_overrides=_local_macro_overrides(sp_list),
            )
        )

    step_counters: dict[str, int] = {}
    annotations: list[RuleAnnotation] = []
    for rule in shard_data["rules"]:
        sp = tuple(rule["section_path"])
        cid = cascade_id_by_path[sp]
        step = step_counters.get(cid, 0)
        step_counters[cid] = step + 1

        atomic_rows = rule.get("atomic_rows", [])
        contexts = [row.get("context", "") for row in atomic_rows if row.get("context")]
        side_conditions = _extract_prose_side_conditions(rule["text"], contexts)
        cond_kind = _infer_conditioning_kind(rule["text"], contexts, side_conditions)
        rule_family = _infer_rule_family(rule["text"], atomic_rows, side_conditions)
        has_placeholder = _has_algebraic_placeholder(rule["text"], atomic_rows)

        annotations.append(
            RuleAnnotation(
                rule_id=rule["rule_id"],
                cascade_id=cid,
                step_order=step,
                rule_family=rule_family,
                conditioning_kind=cond_kind,
                prose_side_conditions=side_conditions,
                has_algebraic_placeholder=has_placeholder,
            )
        )

    return ShardExtractionOutput(
        shard_id=shard_id,
        cascades=cascades,
        rule_annotations=annotations,
    )


# ---------------------------------------------------------------------------
# Validation Logic
# ---------------------------------------------------------------------------


def _load_valid_table_ids(shard_path: Path, inventory_tables_path: Path | None = None) -> set[str]:
    """Load valid TBL_* IDs from inventory_tables.json."""
    candidates = [
        inventory_tables_path,
        shard_path.parent / "inventory_tables.json",
        DEFAULT_INVENTORY_TABLES_PATH,
    ]
    for path in candidates:
        if path is not None and path.exists():
            doc = json.loads(path.read_text(encoding="utf-8"))
            return {t["table_id"] for t in doc.get("tables", [])}
    raise FileNotFoundError(
        "Could not locate inventory_tables.json to validate bound_inventory_table_ids."
    )


def validate_shard_output(
    shard_path: Path,
    out_path: Path,
    inventory_tables_path: Path | None = None,
) -> ShardExtractionOutput:
    """Strictly validate an extraction output JSON against its input shard and inventory tables."""
    shard_data = json.loads(shard_path.read_text(encoding="utf-8"))
    raw_out = out_path.read_text(encoding="utf-8")
    parsed = ShardExtractionOutput.model_validate_json(raw_out)

    errors: list[str] = []

    if parsed.shard_id != shard_data["shard_id"]:
        errors.append(f"shard_id mismatch: output={parsed.shard_id!r} vs input={shard_data['shard_id']!r}")

    # 100% rule_id bijection check
    in_ids = [r["rule_id"] for r in shard_data["rules"]]
    out_ids = [r.rule_id for r in parsed.rule_annotations]
    in_set = set(in_ids)
    out_set = set(out_ids)
    if len(in_ids) != len(in_set):
        errors.append(f"Input shard {shard_data['shard_id']} contains duplicate rule_ids.")
    missing = sorted(in_set - out_set)
    extra = sorted(out_set - in_set)
    if missing:
        errors.append(f"Missing {len(missing)} rule_id(s): {missing[:10]}")
    if extra:
        errors.append(f"Unexpected {len(extra)} extra rule_id(s): {extra[:10]}")

    # Validate TBL_* references against inventory_tables.json
    valid_table_ids = _load_valid_table_ids(shard_path, inventory_tables_path)
    bad_tables: list[str] = []
    for cascade in parsed.cascades:
        for tid in cascade.bound_inventory_table_ids:
            if tid not in valid_table_ids:
                bad_tables.append(f"{cascade.cascade_id}:{tid}")
    if bad_tables:
        errors.append(f"Unknown bound_inventory_table_ids: {bad_tables}")

    if errors:
        raise ValueError("; ".join(errors))
    return parsed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step B diachronic shard schema prefill and strict validator."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("prefill", help="Generate deterministic heuristic draft output JSON.")
    p_pre.add_argument("shard_json", type=Path, help="Input shard_XX.json path")
    p_pre.add_argument("out_json", type=Path, help="Output prefilled JSON path")

    p_val = sub.add_parser("validate", help="Strictly validate extraction output JSON against shard.")
    p_val.add_argument("shard_json", type=Path, help="Input shard_XX.json path")
    p_val.add_argument("out_json", type=Path, help="Output extraction JSON path to validate")
    p_val.add_argument(
        "--inventory-tables",
        type=Path,
        default=None,
        help="Optional override path to inventory_tables.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "prefill":
        shard_data = json.loads(args.shard_json.read_text(encoding="utf-8"))
        draft = build_prefill(shard_data)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(draft.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"PREFILLED: {draft.shard_id} -> {args.out_json} "
            f"({len(draft.rule_annotations)} rules, {len(draft.cascades)} cascades)"
        )
        return 0

    if args.command == "validate":
        try:
            validated = validate_shard_output(
                args.shard_json,
                args.out_json,
                inventory_tables_path=args.inventory_tables,
            )
        except Exception as exc:  # noqa: BLE001 - CLI boundary reports validation errors cleanly
            print(f"INVALID ({args.out_json}): {exc}", file=sys.stderr)
            return 1
        table_refs = sum(len(c.bound_inventory_table_ids) for c in validated.cascades)
        print(
            f"VALID: {validated.shard_id} "
            f"({len(validated.rule_annotations)} rules, {len(validated.cascades)} cascades, "
            f"{table_refs} bound table refs)"
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
