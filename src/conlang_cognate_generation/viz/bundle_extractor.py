"""Extract compact, JSON-serializable multi-family payloads from SynthPhylo bundles.

Reads a generated SynthPhylo bundle directory (CLDF CSVs, ``tree.nwk``,
``generation_manifest.json``, ``phoneme_classes.json``,
``identifiability_oracle.json``, and ``truth/*.json``) using strictly Python
standard-library modules (zero ``matplotlib``, ``PIL``, ``lingpy``, or
``scipy`` runtime dependencies).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
import json
import math
from pathlib import Path
import re
from typing import Any

from conlang_cognate_generation.phonology.features import (
    get_feature_vector,
    is_boundary_token,
    is_chao_tone_token,
)
from conlang_cognate_generation.viz.reconstruction_extractor import (
    extract_reconstruction_payload,
    load_submission_artifacts,
    parse_submission_spec,
)

INSPECTOR_SCHEMA_VERSION = "synthphylo-inspector-v1"
_MAX_SLOT_CANDIDATES_DISPLAY = 6
_MAX_RULE_EXTENSION_SAMPLES = 6


def _round_opt(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_if_exists(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# Pure-Python rooted Newick parser (supports arbitrary polytomies & lengths)
# ---------------------------------------------------------------------------


def _tokenize_newick(newick: str) -> list[tuple[str, bool]]:
    text = newick.strip()
    if text.endswith(";"):
        text = text[:-1].strip()
    tokens: list[tuple[str, bool]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == ";":
            raise ValueError(f"Unexpected ';' inside Newick string at index {i}")
        if ch in "(),:":
            tokens.append((ch, False))
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                if text[i] == quote:
                    if i + 1 < n and text[i + 1] == quote:
                        buf.append(quote)
                        i += 2
                        continue
                    i += 1  # consume closing quote
                    closed = True
                    break
                buf.append(text[i])
                i += 1
            if not closed:
                raise ValueError("Unterminated quoted label in Newick string")
            tokens.append(("".join(buf), True))
            continue
        start = i
        while i < n and text[i] not in "(),: \t\r\n;'\"":
            i += 1
        tokens.append((text[start:i], False))
    return tokens


def parse_newick_tree(newick: str) -> dict[str, Any]:
    """Parse a rooted Newick string into exact node timestamps, branches, and cladogram y-order."""
    tokens = _tokenize_newick(newick)
    if not tokens:
        raise ValueError("Empty Newick string")

    pos = 0
    anon_counter = 0

    def _next_anon() -> str:
        nonlocal anon_counter
        anon_counter += 1
        return f"INT_{anon_counter:02d}"

    def _is_delim(idx: int, delim: str) -> bool:
        return idx < len(tokens) and not tokens[idx][1] and tokens[idx][0] == delim

    def _parse_subtree() -> dict[str, Any]:
        nonlocal pos
        children: list[dict[str, Any]] = []
        if _is_delim(pos, "("):
            pos += 1  # consume '('
            if _is_delim(pos, ")"):
                raise ValueError(f"Empty parentheses '()' in Newick at token index {pos}")
            while True:
                children.append(_parse_subtree())
                if _is_delim(pos, ","):
                    pos += 1
                    continue
                if _is_delim(pos, ")"):
                    pos += 1
                    break
                raise ValueError(f"Malformed Newick near token index {pos}: {tokens[pos:pos + 4]!r}")

        name = ""
        has_name = False
        if pos < len(tokens) and (tokens[pos][1] or tokens[pos][0] not in ("(", ")", ",", ":")):
            name = tokens[pos][0]
            has_name = True
            pos += 1

        length = 0.0
        has_length = False
        if _is_delim(pos, ":"):
            pos += 1
            if pos >= len(tokens) or (not tokens[pos][1] and tokens[pos][0] in ("(", ")", ",", ":")):
                raise ValueError("Expected branch length after ':' in Newick")
            raw_len = tokens[pos][0]
            length = float(raw_len)
            if not math.isfinite(length):
                raise ValueError(f"Non-finite branch length in Newick: {raw_len!r}")
            has_length = True
            pos += 1

        if not children and not has_name and not has_length:
            raise ValueError(f"Empty node in Newick near token index {pos}: {tokens[pos:pos + 4]!r}")

        if not name:
            name = _next_anon()
        return {"id": name, "length": max(0.0, length), "children": children}

    root_raw = _parse_subtree()
    if pos != len(tokens):
        raise ValueError(f"Unexpected trailing token in Newick at index {pos}: {tokens[pos:pos + 4]!r}")

    nodes: list[dict[str, Any]] = []
    branches: list[dict[str, Any]] = []
    leaf_counter = 0
    max_time = 0.0

    def _assign_layout(raw: dict[str, Any], parent_id: str | None, t_start: float, depth: int) -> float:
        nonlocal leaf_counter, max_time
        node_id = str(raw["id"])
        length = float(raw["length"]) if parent_id is not None else 0.0
        t_end = t_start + length
        if t_end > max_time:
            max_time = t_end

        children_raw = raw["children"]
        is_leaf = len(children_raw) == 0
        is_root = parent_id is None

        node_rec: dict[str, Any] = {
            "id": node_id,
            "parent_id": parent_id,
            "children": [str(c["id"]) for c in children_raw],
            "branch_length_ky": round(length, 6),
            "t_start_ky": round(t_start, 6),
            "t_end_ky": round(t_end, 6),
            "is_leaf": is_leaf,
            "is_root": is_root,
            "depth": depth,
            "y_order": 0.0,
        }
        nodes.append(node_rec)

        if parent_id is not None:
            branches.append(
                {
                    "id": f"{parent_id}->{node_id}",
                    "parent_id": parent_id,
                    "child_id": node_id,
                    "t_start_ky": round(t_start, 6),
                    "t_end_ky": round(t_end, 6),
                    "duration_ky": round(length, 6),
                    "is_terminal": is_leaf,
                }
            )

        if is_leaf:
            y_val = float(leaf_counter)
            leaf_counter += 1
        else:
            child_ys = [_assign_layout(child, node_id, t_end, depth + 1) for child in children_raw]
            y_val = sum(child_ys) / len(child_ys)

        node_rec["y_order"] = round(y_val, 4)
        return y_val

    _assign_layout(root_raw, None, 0.0, 0)

    return {
        "root_id": str(root_raw["id"]),
        "root_depth_ky": round(max_time, 6),
        "newick": newick.strip(),
        "nodes": nodes,
        "branches": branches,
    }


def _parse_segment_slice(slice_str: str, n_tokens: int) -> tuple[int, int]:
    text = (slice_str or "").strip()
    if ":" in text:
        parts = text.split(":", 1)
        return int(parts[0]), int(parts[1])
    if text.isdigit():
        idx = int(text)
        return idx, idx
    return 1, max(1, n_tokens)


def _is_affix_etymon(etymon: str) -> bool:
    return (
        "_AFF_" in etymon
        or "_AFFIX_" in etymon
        or etymon.startswith("AFF_")
        or etymon.startswith("AFFIX_")
    )


def _is_redup_etymon(etymon: str) -> bool:
    return "_REDUP" in etymon or etymon.startswith("REDUP")


def _infer_leaf_slice_roles(
    tokens: list[str],
    slices: list[dict[str, Any]],
    *,
    truth_slice_roles: Mapping[tuple[int, int], str] | None = None,
) -> None:
    """Populate `role` on each leaf morpheme slice using paradigm truth, etymon hints, or boundary tokens."""
    if not slices:
        return
    if len(slices) == 1:
        sl = slices[0]
        if truth_slice_roles and (sl["start"], sl["end"]) in truth_slice_roles:
            sl["role"] = truth_slice_roles[(sl["start"], sl["end"])]
        else:
            sl["role"] = "root"
        return

    truth_assigned: set[int] = set()
    root_idx: int | None = None
    for idx, sl in enumerate(slices):
        key = (sl["start"], sl["end"])
        if truth_slice_roles and key in truth_slice_roles:
            sl["role"] = truth_slice_roles[key]
            truth_assigned.add(idx)
            if sl["role"] == "root" and root_idx is None:
                root_idx = idx

    if len(truth_assigned) == len(slices):
        return

    def _left_tok(sl: Mapping[str, Any]) -> str | None:
        s = sl["start"]
        return tokens[s - 2] if s >= 2 and s - 2 < len(tokens) else None

    def _right_tok(sl: Mapping[str, Any]) -> str | None:
        e = sl["end"]
        return tokens[e] if e < len(tokens) else None

    def _seg_len(sl: Mapping[str, Any]) -> int:
        s, e = max(1, sl["start"]), min(len(tokens), sl["end"])
        return sum(1 for tok in tokens[s - 1 : e] if not is_chao_tone_token(tok) and not is_boundary_token(tok))

    affix_flags = [_is_affix_etymon(str(sl.get("etymon") or "")) for sl in slices]
    redup_flags = [_is_redup_etymon(str(sl.get("etymon") or "")) for sl in slices]

    if root_idx is None:
        root_cands = [
            i for i in range(len(slices))
            if i not in truth_assigned and not affix_flags[i] and not redup_flags[i]
        ]
        if root_cands:
            has_hyphen = any(_left_tok(sl) == "-" or _right_tok(sl) == "-" for sl in slices)
            if any(affix_flags) or not has_hyphen:
                # Truth affix etymons distinguish roots from affixes, or there are no '-' boundaries
                # (compound/fused stems): SynthPhylo's right-headed convention makes the last stem 'root'.
                root_idx = root_cands[-1]
            else:
                # Blind mode with '-' boundaries and no etymon hints:
                # prefer a right-hand compound head ('+' on left), otherwise longest segment slice (tie -> earliest).
                plus_heads = [i for i in root_cands if _left_tok(slices[i]) == "+"]
                if plus_heads:
                    root_idx = plus_heads[-1]
                else:
                    root_idx = max(root_cands, key=lambda i: (_seg_len(slices[i]), -i))
        else:
            root_idx = 0

    for idx, sl in enumerate(slices):
        if idx in truth_assigned:
            continue
        if idx == root_idx:
            sl["role"] = "root"
        elif redup_flags[idx]:
            sl["role"] = "reduplicant"
        elif affix_flags[idx]:
            sl["role"] = "prefix" if idx < root_idx else "suffix"
        else:
            lt = _left_tok(sl)
            rt = _right_tok(sl)
            if lt == "+" or rt == "+":
                sl["role"] = "compound_stem"
            elif lt == "-" or rt == "-":
                sl["role"] = "prefix" if idx < root_idx else "suffix"
            else:
                # Fused multi-stem form without explicit boundary tokens
                sl["role"] = "compound_stem"


def _extract_concept_id_from_form_id(form_id: str, known_concepts: set[str]) -> str | None:
    match = re.search(r"(CONCEPT_\d+)", form_id)
    if match and match.group(1) in known_concepts:
        return match.group(1)
    for cid in sorted(known_concepts, key=lambda c: (-len(c), c)):
        if cid in form_id:
            return cid
    return None


def _extract_any_concept_token(form_id: str) -> str | None:
    match = re.search(r"(CONCEPT_\d+|POOL_\d+)", form_id)
    return match.group(1) if match else None


_COMMON_PARADIGM_CELL_IDS: tuple[str, ...] = (
    "citation",
    "nom_sg",
    "acc_sg",
    "gen_sg",
    "loc_sg",
    "dat_sg",
    "ins_sg",
    "abl_sg",
    "voc_sg",
    "obl_sg",
    "erg_sg",
    "abs_sg",
    "nom_pl",
    "acc_pl",
    "obl_pl",
    "gen_pl",
    "loc_pl",
    "dat_pl",
    "ins_pl",
    "abl_pl",
    "erg_pl",
    "abs_pl",
    "nom_du",
    "obl_du",
    "prs_3sg",
    "prs_1sg",
    "prs_2sg",
    "prs_pl",
    "prs_1pl",
    "prs_2pl",
    "prs_3pl",
    "pst_3sg",
    "pst_1sg",
    "pst_2sg",
    "pst_pl",
    "pst_1pl",
    "pst_2pl",
    "pst_3pl",
    "fut_3sg",
    "fut_1sg",
    "fut_2sg",
    "fut_pl",
    "pfv",
    "imp_2sg",
    "ptcp",
    "inf",
    "pred",
    "attr",
)

_CANONICAL_NOUN_CELL_ORDER: tuple[str, ...] = (
    "citation",
    "nom_sg",
    "acc_sg",
    "gen_sg",
    "loc_sg",
    "dat_sg",
    "ins_sg",
    "abl_sg",
    "voc_sg",
    "obl_sg",
    "erg_sg",
    "abs_sg",
    "nom_pl",
    "acc_pl",
    "obl_pl",
    "gen_pl",
    "loc_pl",
    "dat_pl",
    "ins_pl",
    "abl_pl",
    "erg_pl",
    "abs_pl",
    "nom_du",
    "obl_du",
)

_CANONICAL_VERB_CELL_ORDER: tuple[str, ...] = (
    "citation",
    "prs_3sg",
    "prs_1sg",
    "prs_2sg",
    "prs_pl",
    "prs_1pl",
    "prs_2pl",
    "prs_3pl",
    "pst_3sg",
    "pst_1sg",
    "pst_2sg",
    "pst_pl",
    "pst_1pl",
    "pst_2pl",
    "pst_3pl",
    "fut_3sg",
    "fut_1sg",
    "fut_2sg",
    "fut_pl",
    "pfv",
    "imp_2sg",
    "ptcp",
    "inf",
)

_CANONICAL_ADJ_CELL_ORDER: tuple[str, ...] = (
    "citation",
    "pred",
    "attr",
)

_LEIPZIG_CELL_LABELS: dict[str, str] = {
    "citation": "CITATION",
    "nom_sg": "NOM.SG",
    "acc_sg": "ACC.SG",
    "gen_sg": "GEN.SG",
    "loc_sg": "LOC.SG",
    "dat_sg": "DAT.SG",
    "ins_sg": "INS.SG",
    "abl_sg": "ABL.SG",
    "voc_sg": "VOC.SG",
    "obl_sg": "OBL.SG",
    "erg_sg": "ERG.SG",
    "abs_sg": "ABS.SG",
    "nom_pl": "NOM.PL",
    "acc_pl": "ACC.PL",
    "gen_pl": "GEN.PL",
    "loc_pl": "LOC.PL",
    "dat_pl": "DAT.PL",
    "ins_pl": "INS.PL",
    "abl_pl": "ABL.PL",
    "obl_pl": "OBL.PL",
    "erg_pl": "ERG.PL",
    "abs_pl": "ABS.PL",
    "nom_du": "NOM.DU",
    "obl_du": "OBL.DU",
    "prs_1sg": "PRS.1SG",
    "prs_2sg": "PRS.2SG",
    "prs_3sg": "PRS.3SG",
    "prs_pl": "PRS.PL",
    "prs_1pl": "PRS.1PL",
    "prs_2pl": "PRS.2PL",
    "prs_3pl": "PRS.3PL",
    "pst_1sg": "PST.1SG",
    "pst_2sg": "PST.2SG",
    "pst_3sg": "PST.3SG",
    "pst_pl": "PST.PL",
    "pst_1pl": "PST.1PL",
    "pst_2pl": "PST.2PL",
    "pst_3pl": "PST.3PL",
    "fut_1sg": "FUT.1SG",
    "fut_2sg": "FUT.2SG",
    "fut_3sg": "FUT.3SG",
    "fut_pl": "FUT.PL",
    "imp_2sg": "IMP.2SG",
    "inf": "INF",
    "ptcp": "PTCP",
    "attr": "ATTR",
    "pred": "PRED",
    "pfv": "PFV",
}


def _sort_paradigm_cells_order(cell_ids: Sequence[str], pos: str = "") -> list[str]:
    """Order paradigm cells in canonical grammatical order (NOUN/VERB/ADJ catalog first, then extras)."""
    low_pos = (pos or "").strip().lower()
    if low_pos == "noun":
        primary = _CANONICAL_NOUN_CELL_ORDER
    elif low_pos == "verb":
        primary = _CANONICAL_VERB_CELL_ORDER
    elif low_pos == "adjective":
        primary = _CANONICAL_ADJ_CELL_ORDER
    else:
        primary = _CANONICAL_NOUN_CELL_ORDER + _CANONICAL_VERB_CELL_ORDER + _CANONICAL_ADJ_CELL_ORDER
    rank: dict[str, int] = {}
    for idx, cid in enumerate(primary):
        rank.setdefault(cid, idx)
    unique: list[str] = []
    arrival: dict[str, int] = {}
    for cid in cell_ids:
        s = str(cid).strip()
        if s and s not in arrival:
            arrival[s] = len(unique)
            unique.append(s)
    return sorted(unique, key=lambda c: (rank.get(c, 10_000), arrival[c]))


def _leipzig_cell_label(cell_id: str) -> str:
    low = (cell_id or "").strip().lower()
    if low in _LEIPZIG_CELL_LABELS:
        return _LEIPZIG_CELL_LABELS[low]
    return low.replace("_", ".").upper() if low else "CELL"


def _extract_cell_id_from_form_id(
    form_id: str,
    known_cells: Sequence[str] = (),
) -> str | None:
    """Identify the paradigm cell ID embedded in a raw or mutated form ID."""
    candidates: list[str] = []
    seen: set[str] = set()
    for c in known_cells:
        cs = str(c).strip()
        if cs and cs not in seen:
            seen.add(cs)
            candidates.append(cs)
    for c in _COMMON_PARADIGM_CELL_IDS:
        if c not in seen:
            seen.add(c)
            candidates.append(c)
    candidates.sort(key=lambda s: (-len(s), s))
    for cell_id in candidates:
        if re.search(rf"(?:^|_){re.escape(cell_id)}(?:$|_)", form_id):
            return cell_id
    return None


def _is_citation_form_id(
    form_id: str,
    citation_form_ids: set[str],
    citation_cell_id: str | None,
    known_cells: Sequence[str] = (),
) -> bool:
    """Return True if ``form_id`` is a citation form (including mid-branch mutated IDs)."""
    if not form_id:
        return False
    if form_id in citation_form_ids:
        return True
    cell = _extract_cell_id_from_form_id(form_id, known_cells)
    if citation_cell_id:
        if cell is not None:
            return cell == citation_cell_id
        if re.search(rf"(?:^|_){re.escape(citation_cell_id)}(?:$|_)", form_id):
            return True
        # No cell suffix at all on a form in an isolating/single-cell setup
        return len(known_cells) <= 1
    if cell is not None:
        return cell in ("citation", "nom_sg", "prs_3sg")
    return True


_CLADE_AFFIX_RE = re.compile(r"^clade_(suffix|prefix|infix):([^:]+)(?::added=.*)?$")
_GRAM_FROM_RE = re.compile(r":gram_from=([^:\s;]+)")
_RULE_NOTE_RE = re.compile(r"^R_[^:]+:(.+)$")
_LOAN_NOTE_RE = re.compile(r"^loan:(.+)$")
_POOL_SHIFT_RE = re.compile(r"^pool_shift:([^->]+)->([^:]+)(?::etymon=.*)?$")
_CORE_COLEX_RE = re.compile(r"^core_colex_shift:(.+)$")
_COMPOUND_SIDE_RE = re.compile(r"^compound_(left|right):([^:]+)(?::.*)?$")
_LEVELING_RE = re.compile(r"^paradigm_leveling:([^:]+):from_(.+)$")
_CLASS_MIGRATION_RE = re.compile(r"^class_migration:([^->:\s]+)->([^:\s]+)$")
_CIT_SHIFT_RE = re.compile(r"^citation_shift:([^->]+)->(.+)$")
_PFE_GAIN_NOTE_RE = re.compile(r"^paradigm_feature_gain:([^:]+):([^:]+):([^:]+)(?::.*)?$")
_PFE_LOSS_CIT_NOTE_RE = re.compile(r"^paradigm_feature_loss:([^:]+):([^:]+):citation_shift:([^->]+)->(.+)$")
_PFE_SPLIT_NOTE_RE = re.compile(r"^paradigm_class_split:([^:]+):([^->:]+)->([^:]+)(?::(.+))?$")
_TONE_DRIFT_RE = re.compile(r"^tone_drift:([^->]+)->([^(]+)\(([^)]+)\)$")
_TONE_LOSS_RE = re.compile(r"^tone_loss(?::\s*(.*))?$", re.IGNORECASE)
_TONOEXODUS_RE = re.compile(r"^tonoexodus(?::\s*(.*))?$", re.IGNORECASE)
_EPENTHESIS_AFTER_RE = re.compile(r"^Ø\s*>\s*(\S+)\s+after\s+(\S+)$")
_EPENTHESIS_BEFORE_RE = re.compile(r"^Ø\s*>\s*(\S+)\s+before\s+(\S+)$")
_GOLDSMITH_REDOCK_RE = re.compile(r"^Goldsmith floating tone \S+ redocked (\S+) onto \S+$")
_COAL_TONE_RE = re.compile(r"^coalesced tone merge .+ -> (\S+)$")


def _parse_marginal_segments(raw_val: Any) -> list[str]:
    """Parse marginal phoneme list from either a sequence or delimiter-separated string."""
    if raw_val is None:
        return []
    if isinstance(raw_val, (list, tuple, set)):
        items = [str(s).strip() for s in raw_val]
    else:
        text = str(raw_val).strip()
        if not text or text.lower() in ("none", "null", "false", "0"):
            return []
        items = [s.strip() for s in re.split(r"[,;\s]+", text)]
    out: list[str] = []
    for item in items:
        clean = item.strip("/")
        if clean and clean.lower() != "none" and clean not in out:
            out.append(clean)
    return out


def _extract_loan_provenance(src: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized v0.3 loan provenance (Wanderwort, repairs, marginal segments)."""
    ww_chain = src.get("wanderwort_chain_id") or src.get("ww_chain")
    ww_chain_str = str(ww_chain).strip() if ww_chain not in (None, "", "None") else None

    raw_hop = src.get("wanderwort_hop") if "wanderwort_hop" in src else src.get("ww_hop")
    try:
        ww_hop = int(raw_hop) if raw_hop not in (None, "") else 0
    except (TypeError, ValueError):
        ww_hop = 0

    raw_rep = src.get("phonotactic_repairs") if "phonotactic_repairs" in src else src.get("repairs")
    try:
        repairs = int(raw_rep) if raw_rep not in (None, "") else 0
    except (TypeError, ValueError):
        repairs = 0

    strategy_raw = src.get("repair_strategy")
    strategy = str(strategy_raw).strip() if strategy_raw not in (None, "") else "none"
    marginal = _parse_marginal_segments(
        src.get("imported_marginal_segments")
        if "imported_marginal_segments" in src
        else src.get("marginal")
    )

    notes: list[str] = []
    if ww_hop >= 1:
        notes.append(f"Wanderwort hop #{ww_hop}")
    elif ww_chain_str:
        notes.append("Wanderwort origin")
    if repairs > 0:
        if strategy and strategy.lower() != "none":
            notes.append(f"repaired: {repairs} {strategy}")
        else:
            notes.append(f"repaired: {repairs}")
    if marginal:
        notes.append("imported " + ", ".join(f"/{seg}/" for seg in marginal))

    return {
        "wanderwort_chain_id": ww_chain_str,
        "wanderwort_hop": ww_hop,
        "phonotactic_repairs": repairs,
        "repair_strategy": strategy,
        "imported_marginal_segments": marginal,
        "notes": notes,
    }


def _format_syllable_template_label(max_onset: int, max_coda: int) -> str:
    """Format (max_onset, max_coda) into a compact human syllable template like CV or C(C)VC."""
    onset = "C" if max_onset <= 1 else "C" + "(C)" * (max_onset - 1)
    if max_coda <= 0:
        coda = ""
    elif max_coda == 1:
        coda = "C"
    else:
        coda = "C" + "(C)" * (max_coda - 1)
    return f"{onset}V{coda}"


def _resolve_stressed_token_index(
    tokens: Sequence[str],
    stressed_vowel_index: int | None,
) -> int | None:
    """Resolve 0-based ``stressed_vowel_index`` among syllabic nuclei to its 0-based index in ``tokens``."""
    if stressed_vowel_index is None or stressed_vowel_index < 0:
        return None
    v_ord = 0
    for idx, tok in enumerate(tokens):
        if is_boundary_token(tok) or is_chao_tone_token(tok):
            continue
        bare = tok.lstrip("ˈˌ")
        if not bare:
            continue
        try:
            if get_feature_vector(bare)["syllabic"] == "+":
                if v_ord == stressed_vowel_index:
                    return idx
                v_ord += 1
        except KeyError:
            continue
    return None


def _find_marked_stress_token_index(tokens: Sequence[str]) -> int | None:
    """Return the first 0-based index of a token carrying a leading primary stress mark ``ˈ``."""
    for idx, tok in enumerate(tokens):
        if tok.startswith("ˈ"):
            return idx
    return None


def _format_stress_marked_surface(
    tokens: Sequence[str],
    stressed_token_index: int | None,
    *,
    secondary_token_indices: Sequence[int] | None = None,
) -> str:
    """Format a surface string with primary ``ˈ`` and optional secondary ``ˌ`` stress marks."""
    sec_set = {
        int(i)
        for i in (secondary_token_indices or ())
        if i is not None and int(i) != stressed_token_index
    }
    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        if is_boundary_token(tok):
            continue
        if stressed_token_index is not None and idx == stressed_token_index:
            parts.append(tok if tok.startswith("ˈ") else ("ˈ" + tok.lstrip("ˌ")))
        elif idx in sec_set:
            parts.append(tok if tok.startswith(("ˌ", "ˈ")) else ("ˌ" + tok))
        else:
            parts.append(tok)
    return "".join(parts)


def _select_rule_extension_samples(
    triples: Sequence[Sequence[Any]],
    *,
    max_samples: int = _MAX_RULE_EXTENSION_SAMPLES,
) -> list[dict[str, str]]:
    """Select up to ``max_samples`` concrete ``(concept_id, before, after)`` rule firings, favoring shift diversity."""
    cleaned: list[tuple[str, str, str]] = []
    for raw in triples:
        if not isinstance(raw, (list, tuple)) or len(raw) < 3:
            continue
        cleaned.append((str(raw[0]), str(raw[1]), str(raw[2])))
    if not cleaned or max_samples <= 0:
        return []

    chosen_idx: list[int] = []
    chosen_set: set[int] = set()
    seen_shifts: set[tuple[str, str]] = set()
    seen_concepts: set[str] = set()

    # Pass 1: distinct (before, after) shifts (preferring distinct concepts too)
    for idx, (cid, bef, aft) in enumerate(cleaned):
        if len(chosen_idx) >= max_samples:
            break
        shift_key = (bef, aft)
        if shift_key not in seen_shifts and cid not in seen_concepts:
            chosen_idx.append(idx)
            chosen_set.add(idx)
            seen_shifts.add(shift_key)
            seen_concepts.add(cid)

    # Pass 2: remaining unseen (before, after) shifts even if concept repeats
    for idx, (cid, bef, aft) in enumerate(cleaned):
        if len(chosen_idx) >= max_samples:
            break
        if idx in chosen_set:
            continue
        shift_key = (bef, aft)
        if shift_key not in seen_shifts:
            chosen_idx.append(idx)
            chosen_set.add(idx)
            seen_shifts.add(shift_key)
            seen_concepts.add(cid)

    # Pass 3: fill remaining slots with unseen concepts
    for idx, (cid, _bef, _aft) in enumerate(cleaned):
        if len(chosen_idx) >= max_samples:
            break
        if idx in chosen_set:
            continue
        if cid not in seen_concepts:
            chosen_idx.append(idx)
            chosen_set.add(idx)
            seen_concepts.add(cid)

    # Pass 4: fill any remaining slots in order
    for idx in range(len(cleaned)):
        if len(chosen_idx) >= max_samples:
            break
        if idx not in chosen_set:
            chosen_idx.append(idx)
            chosen_set.add(idx)

    return [
        {"concept_id": cleaned[i][0], "before": cleaned[i][1], "after": cleaned[i][2]}
        for i in chosen_idx
    ]


def _format_prosody_shift_summary(details: Mapping[str, Any]) -> str:
    """Format a v0.3/v2 prosody_shift event's details into a readable summary string."""
    parts: list[str] = []
    prev_stress = details.get("previous_stress_system")
    new_stress = details.get("reanalyzed_stress_system")
    if new_stress not in (None, ""):
        if prev_stress not in (None, "") and str(prev_stress) != str(new_stress):
            parts.append(f"stress shift: {prev_stress} → {new_stress}")
        elif prev_stress in (None, ""):
            parts.append(f"stress shift: → {new_stress}")

    prev_onset = details.get("previous_max_onset")
    new_onset = details.get("max_onset")
    prev_coda = details.get("previous_max_coda")
    new_coda = details.get("max_coda")
    coda_changed = prev_coda is not None and new_coda is not None and prev_coda != new_coda
    onset_changed = prev_onset is not None and new_onset is not None and prev_onset != new_onset
    if coda_changed:
        parts.append(f"syllable drift: max_coda {prev_coda} → {new_coda}")
    if onset_changed:
        parts.append(f"syllable drift: max_onset {prev_onset} → {new_onset}")
    if (coda_changed or onset_changed) and all(v is not None for v in (prev_onset, new_onset, prev_coda, new_coda)):
        try:
            po, no, pc, nc = int(prev_onset), int(new_onset), int(prev_coda), int(new_coda)
            parts[-1] += (
                f" ({_format_syllable_template_label(po, pc)} ({po},{pc}) → "
                f"{_format_syllable_template_label(no, nc)} ({no},{nc}))"
            )
        except (TypeError, ValueError):
            pass

    if parts:
        return "; ".join(parts)
    reason = str(details.get("reason") or "").replace("_", " ").strip()
    if reason:
        return f"Prosody shift ({reason})"
    return "Prosodic / syllable reanalysis"


def _parse_cell_id_list(raw_val: Any) -> list[str]:
    """Parse a comma-separated string or sequence of paradigm cell IDs."""
    if raw_val is None:
        return []
    if isinstance(raw_val, (list, tuple, set)):
        items = [str(x).strip() for x in raw_val]
    else:
        text = str(raw_val).strip()
        if not text or text.lower() in ("none", "null"):
            return []
        items = [x.strip() for x in text.split(",")]
    out: list[str] = []
    for item in items:
        if item and item.lower() not in ("none", "null") and item not in out:
            out.append(item)
    return out


def _extract_cell_pressure_multiplier(details: Mapping[str, Any]) -> float | None:
    """Extract optional cell-count analogical pressure multiplier from morphology event details."""
    for key in (
        "cell_pressure_multiplier",
        "cell_count_analogy_multiplier",
        "analogy_multiplier",
        "cell_count_multiplier",
    ):
        val = details.get(key)
        if val is not None and val != "":
            rounded = _round_opt(val, 2)
            if rounded is not None:
                return rounded
    return None


def _format_paradigm_evolution_summary(op: str, details: Mapping[str, Any]) -> str:
    """Format a v0.4 paradigm feature evolution or class split event into a crisp linguistic summary."""
    op_low = (op or "").strip().lower()
    pos_raw = str(details.get("pos") or "").strip()
    pos_lbl = pos_raw.upper() if pos_raw else "PARADIGM"
    axis = str(details.get("feature_axis") or "").strip()
    new_val = str(details.get("new_value") or "").strip()
    c_before = details.get("cells_before")
    c_after = details.get("cells_after")
    count_part = (
        f" ({c_before}→{c_after} cells)"
        if c_before is not None and c_after is not None
        else ""
    )

    if op_low == "paradigm_feature_gain":
        added = _parse_cell_id_list(details.get("added_cells"))
        axis_part = f" ({axis}: {new_val})" if (axis and new_val) else (f" ({axis})" if axis else "")
        cells_part = (" → " + ", ".join(f"+{c}" for c in added)) if added else ""
        return f"{pos_lbl} +feature{axis_part}{cells_part}{count_part}"

    if op_low == "paradigm_feature_loss":
        removed = _parse_cell_id_list(details.get("removed_cells"))
        axis_part = f" ({axis}: {new_val})" if (axis and new_val) else (f" ({axis})" if axis else "")
        cells_part = (" → " + ", ".join(f"−{c}" for c in removed)) if removed else ""
        return f"{pos_lbl} −feature{axis_part}{cells_part}{count_part}"

    if op_low == "paradigm_class_split":
        new_cls = str(details.get("new_class_id") or "").strip()
        cond = str(details.get("condition") or "").replace("_", " ").strip()
        base = f"{pos_lbl} class split → +{new_cls}" if new_cls else f"{pos_lbl} class split"
        if cond:
            base += f" ({cond})"
        return base

    return f"{pos_lbl} paradigm change"


def _parse_single_note(raw: str, tag: str) -> tuple[str, str | None, str | None]:
    """Parse one raw derivation edge note into ``(human_summary, affix_opt, rule_dsl_opt)``."""
    text = (raw or "").strip()
    if not text:
        return "", None, None

    m = _CLADE_AFFIX_RE.match(text)
    if m:
        kind, segs = m.group(1), m.group(2)
        gram_m = _GRAM_FROM_RE.search(text)
        gram_hint = f"grammaticalized < {gram_m.group(1)}" if gram_m else "clade innovation"
        if kind == "suffix":
            return f"Suffixation: + -{segs} ({gram_hint})", f"-{segs}", None
        if kind == "prefix":
            return f"Prefixation: {segs}- + ({gram_hint})", f"{segs}-", None
        return f"Infixation: -{segs}- ({gram_hint})", f"-{segs}-", None

    m = _RULE_NOTE_RE.match(text)
    if m:
        shift = m.group(1).strip().replace(">", " > ")
        shift = re.sub(r"\s+", " ", shift)
        return f"Sound change: {shift}", None, shift

    m = _EPENTHESIS_AFTER_RE.match(text)
    if m:
        sym, ctx = m.group(1), m.group(2)
        return f"Epenthesis: Ø > {sym} / {ctx} _", None, f"Ø > {sym} / {ctx} _"

    m = _EPENTHESIS_BEFORE_RE.match(text)
    if m:
        sym, ctx = m.group(1), m.group(2)
        return f"Epenthesis: Ø > {sym} / _ {ctx}", None, f"Ø > {sym} / _ {ctx}"

    m = _LOAN_NOTE_RE.match(text)
    if m:
        kv: dict[str, str] = {}
        for part in m.group(1).split(":"):
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip()] = v.strip()
        donor = kv.get("donor") or "contact lineage"
        cryptic = kv.get("cryptic", "").lower() == "true"
        mode = kv.get("mode", "")
        nativized = kv.get("nativized", "0")
        qualifiers: list[str] = []
        if cryptic:
            qualifiers.append("cryptic")
        if mode:
            qualifiers.append(mode)
        desc = f"Borrowed from {donor}"
        if qualifiers:
            desc += f" ({' '.join(qualifiers)} loan)"
        if nativized.isdigit() and int(nativized) > 0:
            desc += f", {nativized} nativization rule(s)"
        loan_prov = _extract_loan_provenance(kv)
        if loan_prov["notes"]:
            desc += " [" + "; ".join(loan_prov["notes"]) + "]"
        return desc, None, None

    if _POOL_SHIFT_RE.match(text):
        return "Semantic shift (lexical replacement from latent pool)", None, None

    m = _CORE_COLEX_RE.match(text)
    if m:
        kv_colex: dict[str, str] = {}
        for part in m.group(1).split(":"):
            if "=" in part:
                k, v = part.split("=", 1)
                kv_colex[k.strip()] = v.strip()
        src_cid = kv_colex.get("from", "")
        mode = kv_colex.get("mode", "")
        desc = f"colexified/derived ← {src_cid}" if src_cid else "colexified/derived semantic shift"
        if mode:
            desc += f" ({mode})"
        return desc, None, None

    m = _COMPOUND_SIDE_RE.match(text)
    if m:
        return f"Compounding (stem from {m.group(2)})", None, None

    if text.startswith("fresh_coinage:"):
        return "Fresh lexical coinage", None, None

    has_contagion = text.endswith(":contagion")
    base_text = text[: -len(":contagion")] if has_contagion else text

    m = _CLASS_MIGRATION_RE.match(base_text)
    if m:
        desc = f"class shift: {m.group(1)} → {m.group(2)}"
        if has_contagion:
            desc += " (class contagion)"
        return desc, None, None

    m = _LEVELING_RE.match(base_text)
    if m:
        cell_lbl = _leipzig_cell_label(m.group(2))
        desc = f"Analogical leveling (modeled on {cell_lbl})"
        if has_contagion:
            desc += "; class contagion"
        return desc, None, None

    if text.startswith("compound_leveling_from_simplex:"):
        return "Analogical leveling from simplex stem", None, None

    m = _CIT_SHIFT_RE.match(text)
    if m:
        old_lbl = _leipzig_cell_label(m.group(1))
        new_lbl = _leipzig_cell_label(m.group(2))
        return f"Citation form shift: {old_lbl} → {new_lbl}", None, None

    m = _PFE_GAIN_NOTE_RE.match(text)
    if m:
        axis, new_val, cell_id = m.group(1), m.group(2), m.group(3)
        return f"+feature ({axis}: {new_val}) → +{cell_id}", None, None

    m = _PFE_LOSS_CIT_NOTE_RE.match(text)
    if m:
        axis, new_val, old_c, new_c = m.group(1), m.group(2), m.group(3), m.group(4)
        return (
            f"−feature ({axis}: {new_val}); citation shift: {_leipzig_cell_label(old_c)} → {_leipzig_cell_label(new_c)}",
            None,
            None,
        )

    m = _PFE_SPLIT_NOTE_RE.match(text)
    if m:
        pos_s, _old_cls, new_cls, cond = m.group(1), m.group(2), m.group(3), m.group(4)
        base = f"{pos_s.upper()} class split → +{new_cls}"
        if cond:
            base += f" ({cond.replace('_', ' ')})"
        return base, None, None

    if text.startswith("reduplication:"):
        mode = text.split(":", 1)[1].replace("_", " ")
        return f"Reduplication ({mode})", None, None

    if text.startswith("fused_boundaries:"):
        syms = text.split(":", 1)[1]
        return f"Morpheme boundary fusion ({syms} boundary lost)", None, None

    m = _TONE_DRIFT_RE.match(text)
    if m:
        return f"Tonal drift: {m.group(1)} → {m.group(2)} ({m.group(3)})", None, None

    m = _TONOEXODUS_RE.match(text)
    if m:
        detail = (m.group(1) or "").strip()
        if detail and "S_F_" not in detail and "F_" not in detail:
            return f"Tone loss (tonoexodus): {detail.replace('_', ' ')}", None, None
        return "Tone loss (tonoexodus)", None, None

    m = _TONE_LOSS_RE.match(text)
    if m:
        detail = (m.group(1) or "").strip()
        if detail and "S_F_" not in detail and "F_" not in detail:
            return f"Tone loss ({detail.replace('_', ' ')})", None, None
        return "Tone loss (tonoexodus)", None, None

    m = _GOLDSMITH_REDOCK_RE.match(text)
    if m:
        return f"Floating tone re-docked ({m.group(1)})", None, None

    m = _COAL_TONE_RE.match(text)
    if m:
        return f"Tone coalescence → {m.group(1)}", None, None

    if text.startswith("sporadic:"):
        kind = text.split(":", 1)[1].replace("_", " ")
        return f"Sporadic sound change ({kind})", None, None

    if text.startswith("leaf_transcription:"):
        slip = text.split(":", 1)[1].replace(":", " · ").replace("_", " ")
        return f"Transcription noise ({slip})", None, None

    if text.startswith("lexical_diffusion_skip:"):
        return "Lexical diffusion exception (form unchanged)", None, None

    if text.startswith("coda ") and "-> tone " in text:
        body = text[len("coda "):].replace(" -> ", " → ")
        return "Coda tonogenesis: -" + body, None, None
    if text.startswith("voiced onset ") and "-> register " in text:
        body = text[len("voiced onset "):].replace(" -> ", " → ")
        return "Onset registrogenesis: " + body, None, None
    if text.startswith("onset register split -> "):
        body = text[len("onset register split -> "):].replace(" -> ", " → ")
        return f"Onset register split → {body}", None, None
    if text.startswith("onset devoicing "):
        return "Onset devoicing: " + text[len("onset devoicing "):], None, None
    if text.startswith("tone-box merger "):
        return "Tonal merger: " + text[len("tone-box merger "):], None, None
    if text.startswith("contour drift "):
        return "Contour drift: " + text[len("contour drift "):], None, None
    if text.startswith("vowel harmony "):
        return "Vowel harmony" + text[len("vowel harmony"):], None, None
    if text.startswith("metathesis "):
        return "Metathesis: " + text[len("metathesis "):], None, None
    if text.endswith(" > Ø"):
        return f"Deletion: {text}", None, text
    if " + " in text and " > " in text:
        return f"Coalescence: {text}", None, text
    if " > " in text:
        prefix = "Phonological split" if tag == "SPLIT" else "Sound change"
        return f"{prefix}: {text}", None, text

    # Strip any trailing raw SegSlot IDs if an unknown machine string appears
    cleaned = re.sub(r":added=S_F_[^\s;]+", "", text)
    return cleaned, None, None


def _summarize_derivation_step(
    tag: str,
    raw_notes: Sequence[str],
    rule_dsl: str | None,
) -> tuple[str, str | None, str | None]:
    """Summarize one collapsed derivation step into ``(summary, affix_opt, rule_dsl_opt)``."""
    # Special handling when multiple compound_left / compound_right edges collapsed together
    if tag == "COMPOUND" and raw_notes:
        stems: list[str] = []
        for rn in raw_notes:
            m = _COMPOUND_SIDE_RE.match(rn.strip())
            if m and m.group(2) not in stems:
                stems.append(m.group(2))
        if stems:
            return f"Compounding: {' + '.join(stems)}", None, rule_dsl

    summaries: list[str] = []
    affix_out: str | None = None
    dsl_out = rule_dsl
    for rn in raw_notes:
        s, aff, dsl_hint = _parse_single_note(rn, tag)
        if s and s not in summaries:
            summaries.append(s)
        if aff and not affix_out:
            affix_out = aff
        if dsl_hint and not dsl_out:
            dsl_out = dsl_hint

    if summaries:
        return "; ".join(summaries[:3]), affix_out, dsl_out

    if dsl_out:
        return f"Sound change: {dsl_out}", affix_out, dsl_out

    fallback_by_tag = {
        "SUB": "Sound change",
        "DEL": "Segment deletion",
        "INS": "Segment epenthesis",
        "COAL": "Segment coalescence",
        "SPLIT": "Phonological split",
        "META": "Metathesis",
        "TRANSPHON": "Tonogenesis / transphonologization",
        "TONOGENESIS": "Tonogenesis",
        "TONE_DRIFT": "Tonal drift",
        "TONE_LOSS": "Tone loss (tonoexodus)",
        "PROSODY_SHIFT": "Prosody / syllable shift",
        "COMP_LEN": "Compensatory lengthening",
        "REDOCK": "Tone re-docking",
        "FUSION": "Morpheme boundary fusion",
        "AFFIX": "Affixation",
        "COMPOUND": "Compounding",
        "REDUP": "Reduplication",
        "ANALOGY": "Analogical leveling",
        "CITATION_SHIFT": "Citation form shift",
        "CELL_GAIN": "Paradigm feature gain (+cells)",
        "CELL_LOSS": "Paradigm feature loss (−cells)",
        "CLASS_SPLIT": "Inflectional class split",
        "SEM_SHIFT": "Semantic shift",
        "LOAN": "Lexical borrowing",
        "NOISE": "Transcription noise",
        "SOUND_CHANGE": "Sound change",
    }
    return fallback_by_tag.get(tag, tag.replace("_", " ").title()), affix_out, dsl_out


_TONE_META_KEYS: tuple[str, ...] = (
    "tone_regime",
    "tone_domain",
    "affix_tone_policy",
    "sandhi_regime",
)


def _extract_node_tone_meta(
    nid: str,
    proto_lexicons: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, str]:
    """Extract optional v0.2 lineage tone metadata gracefully (empty dict on older bundles)."""
    meta: dict[str, str] = {}

    def _merge_dict(src: Any) -> None:
        if not isinstance(src, Mapping):
            return
        for k in _TONE_META_KEYS:
            if k not in meta and src.get(k) not in (None, ""):
                meta[k] = str(src[k]).strip().lower()

    # 1. Per-node structured maps in proto_lexicons.json (incl. v21 node_tone_constraint_configs)
    for map_key in (
        "node_tone_metadata",
        "node_prosody",
        "node_tone_profiles",
        "node_tone_constraint_configs",
    ):
        nmap = proto_lexicons.get(map_key)
        if isinstance(nmap, Mapping):
            _merge_dict(nmap.get(nid))

    # 2. Per-node flat maps in proto_lexicons.json (e.g., node_tone_regimes[nid])
    flat_map_keys = (
        ("node_tone_regimes", "tone_regime"),
        ("node_tone_domains", "tone_domain"),
        ("node_affix_tone_policies", "affix_tone_policy"),
        ("node_sandhi_regimes", "sandhi_regime"),
    )
    for map_key, field_key in flat_map_keys:
        if field_key in meta:
            continue
        nmap = proto_lexicons.get(map_key)
        if isinstance(nmap, Mapping) and nmap.get(nid) not in (None, ""):
            meta[field_key] = str(nmap[nid]).strip().lower()

    # 3. Dict-valued node_inventories[nid] if a v0.2 export nests tone metadata there
    raw_inv = (proto_lexicons.get("node_inventories") or {}).get(nid)
    if isinstance(raw_inv, Mapping):
        _merge_dict(raw_inv)

    # 4. Family-level config_snapshot fallback (when blind_mode=False or config present)
    cfg = manifest.get("config_snapshot")
    if isinstance(cfg, Mapping):
        for sub_key in ("prosody", "tone", "phonology"):
            _merge_dict(cfg.get(sub_key))
        _merge_dict(cfg)

    return meta


def _strip_tones_and_boundaries(text: str) -> str:
    return re.sub(r"[¹²³⁴⁵+\-\s]", "", text or "")


_PREVIEW_TRAILING_TAGS: frozenset[str] = frozenset(
    {"TONOGENESIS", "TRANSPHON", "TONE_DRIFT", "TONE_LOSS", "FUSION", "REDOCK"}
)


def _attach_branch_form_previews(
    steps: list[dict[str, Any]],
    forms_by_node: Mapping[str, Sequence[Mapping[str, Any]]],
    branch_by_id: Mapping[str, Mapping[str, Any]],
) -> None:
    """Attach conservative before/after form hints on branch steps when deterministically valid."""
    by_branch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for st in steps:
        by_branch[st["branch_id"]].append(st)

    for bid, bsteps in by_branch.items():
        brec = branch_by_id.get(bid)
        if not brec:
            continue
        p_forms = forms_by_node.get(brec["parent_id"]) or []
        c_forms = forms_by_node.get(brec["child_id"]) or []
        if not p_forms or not c_forms:
            continue
        p_form = str(p_forms[0].get("form") or "")
        c_form = str(c_forms[0].get("form") or "")
        if not p_form or not c_form:
            continue

        # Only attach previews to steps that touch the citation form
        cit_steps = [s for s in bsteps if s.get("affects_citation", True)]
        if not cit_steps:
            continue

        if len(cit_steps) == 1:
            if p_form != c_form:
                cit_steps[0]["before_form"] = p_form
                cit_steps[0]["after_form"] = c_form
            continue

        # Multi-step deterministic preview strictly limited to leading AFFIX step(s)
        # followed by at most one tone/boundary-only trailing step whose segments match c_form.
        affix_end = 0
        while affix_end < len(cit_steps) and cit_steps[affix_end]["tag"] == "AFFIX":
            affix_end += 1
        if affix_end == 0:
            continue
        trailing = cit_steps[affix_end:]
        if len(trailing) > 1:
            continue
        if trailing and trailing[0]["tag"] not in _PREVIEW_TRAILING_TAGS:
            continue

        cur = p_form
        affix_previews: list[tuple[dict[str, Any], str, str]] = []
        valid = True
        for st in cit_steps[:affix_end]:
            aff = st.get("affix")
            if not aff or (len(aff) >= 2 and aff.startswith("-") and aff.endswith("-")):
                valid = False
                break
            if aff.startswith("-"):
                nxt = f"{cur}{aff}"
            elif aff.endswith("-"):
                nxt = f"{aff}{cur}"
            else:
                nxt = f"{cur}-{aff}"
            affix_previews.append((st, cur, nxt))
            cur = nxt

        if not valid:
            continue
        if _strip_tones_and_boundaries(cur) != _strip_tones_and_boundaries(c_form):
            continue
        if not trailing and cur.replace("-", "").replace("+", "") != c_form:
            continue

        for st, b_form, a_form in affix_previews:
            st["before_form"] = b_form
            st["after_form"] = a_form
        if trailing:
            t_st = trailing[0]
            if t_st["tag"] == "FUSION":
                if cur != c_form:
                    t_st["before_form"] = cur
                    t_st["after_form"] = c_form
            elif cur.replace("-", "").replace("+", "") != c_form:
                t_st["before_form"] = cur
                t_st["after_form"] = c_form


def _slices_from_blind_paradigm_tokens(
    tokens: list[str],
    etymon_id: str,
    *,
    citation_stem_tokens: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Infer 1-based contiguous morpheme slices for a blind CLDF paradigm cell."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for one_idx, tok in enumerate(tokens, start=1):
        if is_boundary_token(tok):
            if start is not None:
                spans.append((start, one_idx - 1))
                start = None
        elif start is None:
            start = one_idx
    if start is not None:
        spans.append((start, len(tokens)))
    if not spans:
        return []
    if len(spans) == 1:
        s0, e0 = spans[0]
        return [{"start": s0, "end": e0, "role": "root", "etymon": etymon_id}]

    # Identify the root span (match citation stem tokens if available; else first span)
    root_idx = 0
    if citation_stem_tokens:
        cit_seg = tuple(t for t in citation_stem_tokens if not is_chao_tone_token(t))
        best_score = -1
        for i, (s, e) in enumerate(spans):
            seg = tuple(t for t in tokens[s - 1 : e] if not is_chao_tone_token(t))
            if seg == cit_seg:
                root_idx = i
                break
            shared = sum(1 for a, b in zip(seg, cit_seg) if a == b)
            if shared > best_score:
                best_score = shared
                root_idx = i

    slices: list[dict[str, Any]] = []
    for i, (s, e) in enumerate(spans):
        if i == root_idx:
            role = "root"
        else:
            left_tok = tokens[s - 2] if s >= 2 else None
            right_tok = tokens[e] if e < len(tokens) else None
            if left_tok == "+" or right_tok == "+":
                role = "compound_stem"
            elif i < root_idx:
                role = "prefix"
            else:
                role = "suffix"
        slices.append({"start": s, "end": e, "role": role, "etymon": etymon_id if role == "root" else ""})
    return slices


def _compact_paradigm_wordform(
    wf: Mapping[str, Any],
    *,
    include_stress: bool = True,
) -> dict[str, Any]:
    """Serialize a ``WordForm`` JSON dict from ``truth/paradigms.json`` without bulky slot features."""
    slots = wf.get("slots") or []
    boundaries = wf.get("boundaries") or []
    tones = wf.get("tones") or []
    syllables = wf.get("syllables") or []
    morphs = {m["morph_id"]: m for m in (wf.get("morphs") or [])}

    slot_pos = {s["slot_id"]: i for i, s in enumerate(slots)}
    slot_morph = {s["slot_id"]: s["morph_id"] for s in slots}
    tone_by_id = {t["tone_id"]: t for t in tones}
    boundary_after = {int(b["after_slot_index"]): str(b["symbol"]) for b in boundaries}

    stressed_nucleus_sid: str | None = None
    secondary_stressed_nucleus_sids: set[str] = set()
    if include_stress:
        for syl in syllables:
            if syl.get("stressed") and syl.get("nucleus_slot_ids"):
                nuc_sid = str(syl["nucleus_slot_ids"][0])
                if stressed_nucleus_sid is None:
                    stressed_nucleus_sid = nuc_sid
                elif nuc_sid != stressed_nucleus_sid:
                    secondary_stressed_nucleus_sids.add(nuc_sid)

    tones_after_slot: dict[int, list[tuple[str, str]]] = defaultdict(list)
    emitted_tones: set[str] = set()

    for syl in syllables:
        tid = syl.get("tone_id")
        if not tid or tid in emitted_tones:
            continue
        tone = tone_by_id.get(tid)
        if not tone or not tone.get("surface_chao"):
            continue
        nuc_id = tone.get("docked_nucleus_slot_id") or (syl.get("nucleus_slot_ids") or [None])[0]
        if nuc_id not in slot_pos:
            continue
        owner_morph = slot_morph[nuc_id]
        nuc_pos = slot_pos[nuc_id]
        all_sids = (
            list(syl.get("onset_slot_ids") or [])
            + list(syl.get("medial_slot_ids") or [])
            + list(syl.get("nucleus_slot_ids") or [])
            + list(syl.get("coda_slot_ids") or [])
        )
        same_morph_indices = [slot_pos[sid] for sid in all_sids if sid in slot_pos and slot_morph[sid] == owner_morph]
        bounded = [
            p
            for p in same_morph_indices
            if p >= nuc_pos
            and all(k not in boundary_after and slots[k + 1]["morph_id"] == owner_morph for k in range(nuc_pos, p))
        ]
        emit_idx = max(bounded) if bounded else (max(same_morph_indices) if same_morph_indices else nuc_pos)
        tones_after_slot[emit_idx].append((str(tone["surface_chao"]), owner_morph))
        emitted_tones.add(tid)

    for tone in tones:
        tid = tone["tone_id"]
        if tid in emitted_tones or not tone.get("surface_chao"):
            continue
        nuc_id = tone.get("docked_nucleus_slot_id")
        if nuc_id and nuc_id in slot_pos:
            tones_after_slot[slot_pos[nuc_id]].append((str(tone["surface_chao"]), slot_morph[nuc_id]))

    tokens: list[str] = []
    owners: list[str | None] = []
    stressed_token_index: int | None = None
    stressed_vowel_index: int | None = None
    secondary_stressed_token_indices: list[int] = []
    vowel_ord = 0
    for idx, slot in enumerate(slots):
        sym = str(slot["symbol"])
        tok_pos = len(tokens)
        if stressed_nucleus_sid is not None:
            bare = sym.lstrip("ˈˌ")
            is_v = False
            try:
                is_v = bool(bare) and get_feature_vector(bare)["syllabic"] == "+"
            except KeyError:
                is_v = False
            sid_str = str(slot.get("slot_id"))
            if sid_str == stressed_nucleus_sid:
                stressed_token_index = tok_pos
                if is_v:
                    stressed_vowel_index = vowel_ord
            elif sid_str in secondary_stressed_nucleus_sids:
                secondary_stressed_token_indices.append(tok_pos)
            if is_v:
                vowel_ord += 1
        tokens.append(sym)
        owners.append(str(slot["morph_id"]))
        for chao, owner in tones_after_slot.get(idx, ()):
            tokens.append(chao)
            owners.append(owner)
        if idx in boundary_after:
            tokens.append(boundary_after[idx])
            owners.append(None)

    slices: list[dict[str, Any]] = []
    cur_m: str | None = None
    cur_start = 0
    for one_idx, owner in enumerate(owners, start=1):
        if owner is None:
            if cur_m is not None:
                m_meta = morphs.get(cur_m, {})
                slices.append(
                    {
                        "start": cur_start,
                        "end": one_idx - 1,
                        "role": str(m_meta.get("role", "root")),
                        "etymon": str(m_meta.get("etymon_id", "")),
                    }
                )
                cur_m = None
            continue
        if cur_m is None:
            cur_m = owner
            cur_start = one_idx
        elif owner != cur_m:
            m_meta = morphs.get(cur_m, {})
            slices.append(
                {
                    "start": cur_start,
                    "end": one_idx - 1,
                    "role": str(m_meta.get("role", "root")),
                    "etymon": str(m_meta.get("etymon_id", "")),
                }
            )
            cur_m = owner
            cur_start = one_idx
    if cur_m is not None:
        m_meta = morphs.get(cur_m, {})
        slices.append(
            {
                "start": cur_start,
                "end": len(owners),
                "role": str(m_meta.get("role", "root")),
                "etymon": str(m_meta.get("etymon_id", "")),
            }
        )

    surface = "".join(tok for tok in tokens if not is_boundary_token(tok))
    out: dict[str, Any] = {
        "form_id": str(wf.get("form_id", "")),
        "form": surface,
        "tokens": tokens,
        "slices": slices,
        "is_loan": bool(wf.get("is_loan", False)),
        "has_noise": bool(wf.get("has_noise", False)),
    }
    if stressed_token_index is not None:
        out["stressed_token_index"] = stressed_token_index
        if secondary_stressed_token_indices:
            out["secondary_stressed_token_indices"] = secondary_stressed_token_indices
        out["stress_marked_form"] = _format_stress_marked_surface(
            tokens,
            stressed_token_index,
            secondary_token_indices=secondary_stressed_token_indices,
        )
        if stressed_vowel_index is not None:
            out["stressed_vowel_index"] = stressed_vowel_index
    return out


def _attach_submissions_to_family(
    fam: dict[str, Any],
    submissions: Sequence[Path | str | tuple[str, Path | str]],
) -> None:
    """Load and attach one or more reconstruction submissions onto an extracted family payload."""
    reconstructions: list[dict[str, Any]] = list(fam.get("reconstructions") or [])
    seen_ids: set[str] = {str(r["submission_id"]) for r in reconstructions if r.get("submission_id")}
    for spec in submissions:
        lbl, path = parse_submission_spec(spec)
        # If prefix matched family_id itself, keep directory/file label instead of duplicating family_id
        effective_label = None if (lbl and lbl == fam.get("family_id")) else lbl
        artifacts = load_submission_artifacts(path, label=effective_label)
        base_id = str(artifacts["label"])
        sub_id = base_id
        if sub_id in seen_ids:
            suffix = 2
            while f"{base_id}_{suffix}" in seen_ids:
                suffix += 1
            sub_id = f"{base_id}_{suffix}"
        seen_ids.add(sub_id)
        reconstructions.append(
            extract_reconstruction_payload(
                fam,
                artifacts,
                parse_newick_fn=parse_newick_tree,
                submission_id=sub_id,
            )
        )
    if reconstructions:
        fam["reconstructions"] = reconstructions


def extract_family_view_payload(
    bundle_dir: Path | str,
    *,
    submissions: Sequence[Path | str | tuple[str, Path | str]] | None = None,
) -> dict[str, Any]:
    """Read one exported SynthPhylo bundle directory into a compact JSON-serializable view payload.

    Supports both standard SynthPhylo bundles (``cldf/`` + ``truth/``) and zero-leakage
    ``--blind-leaf-bundle`` directories (``solver_input/cldf/`` + ``truth/`` +
    ``truth/cldf_truth/``), and optionally attaches one or more solver reconstruction
    submissions for side-by-side comparison.
    """
    root = Path(bundle_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"SynthPhylo bundle directory not found: {root}")

    truth_dir = root / "truth"
    solver_input_dir = root / "solver_input"
    cldf_truth_dir = truth_dir / "cldf_truth"

    manifest = (
        _load_json_if_exists(root / "generation_manifest.json")
        or _load_json_if_exists(truth_dir / "generation_manifest.json")
        or _load_json_if_exists(solver_input_dir / "blind_manifest.json")
    )
    if manifest is None:
        raise FileNotFoundError(f"Missing generation_manifest.json in {root}")

    is_blind_leaf_bundle = (solver_input_dir / "cldf").is_dir() and not (root / "cldf").is_dir()
    family_id = str(manifest.get("family_id") or manifest.get("dataset_id") or root.name)
    cldf_dir = (solver_input_dir / "cldf") if is_blind_leaf_bundle else (root / "cldf")

    # Load sidecars (auto-detecting standard vs --blind-leaf-bundle paths)
    proto_lexicons = _load_json_if_exists(truth_dir / "proto_lexicons.json") or {}
    branch_rules_file = _load_json_if_exists(truth_dir / "branch_rules.json") or {}
    rule_extensions_file = _load_json_if_exists(truth_dir / "rule_extensions.json") or {}
    typology_tail_file = _load_json_if_exists(truth_dir / "typology_tail_events.json") or {}
    events_file = _load_json_if_exists(truth_dir / "events.json") or {}
    traces_file = _load_json_if_exists(truth_dir / "derivation_traces.json") or {}
    paradigms_file = _load_json_if_exists(truth_dir / "paradigms.json") or {}
    phoneme_classes_file = (
        _load_json_if_exists(root / "phoneme_classes.json")
        or _load_json_if_exists(truth_dir / "full_phoneme_classes.json")
        or _load_json_if_exists(solver_input_dir / "leaf_phoneme_classes.json")
        or {}
    )
    oracle_file = (
        _load_json_if_exists(root / "identifiability_oracle.json")
        or _load_json_if_exists(truth_dir / "identifiability_oracle.json")
        or {}
    )

    # Load CLDF CSVs (plus held-out truth/cldf_truth/*.csv for --blind-leaf-bundle)
    languages_rows = _read_csv_if_exists(cldf_dir / "languages.csv")
    parameters_rows = _read_csv_if_exists(cldf_dir / "parameters.csv")
    forms_rows = _read_csv_if_exists(cldf_dir / "forms.csv")
    cognates_rows = (
        _read_csv_if_exists(cldf_dir / "cognates.csv")
        or _read_csv_if_exists(cldf_truth_dir / "cognates.csv")
    )
    trees_rows = (
        _read_csv_if_exists(cldf_dir / "trees.csv")
        or _read_csv_if_exists(cldf_truth_dir / "trees.csv")
    )
    cldf_paradigms_rows = _read_csv_if_exists(cldf_dir / "paradigms.csv")
    forms_loans_rows = _read_csv_if_exists(cldf_truth_dir / "forms_loans.csv")
    paradigms_etymons_rows = _read_csv_if_exists(cldf_truth_dir / "paradigms_etymons.csv")

    # Resolve blind_leaf_id_map (blind_leaf_id -> true_leaf_id) when present
    blind_leaf_id_map: dict[str, str] = {
        str(k): str(v)
        for k, v in (proto_lexicons.get("blind_leaf_id_map") or {}).items()
        if k and v
    }
    if not blind_leaf_id_map and isinstance(manifest.get("blind_leaf_id_map"), Mapping):
        blind_leaf_id_map = {
            str(k): str(v)
            for k, v in manifest["blind_leaf_id_map"].items()
            if k and v
        }
    if not blind_leaf_id_map:
        wl_input = _load_json_if_exists(solver_input_dir / "wordlist_input.json") or {}
        if isinstance(wl_input.get("blind_leaf_id_map"), Mapping):
            blind_leaf_id_map = {
                str(k): str(v)
                for k, v in wl_input["blind_leaf_id_map"].items()
                if k and v
            }
    if not blind_leaf_id_map and forms_loans_rows:
        for flr in forms_loans_rows:
            bl = str(flr.get("Language_ID") or "").strip()
            rl = str(flr.get("Raw_Language_ID") or "").strip()
            if bl and rl:
                blind_leaf_id_map[bl] = rl
    if not blind_leaf_id_map and paradigms_etymons_rows:
        for per in paradigms_etymons_rows:
            bl = str(per.get("Language_ID") or "").strip()
            rl = str(per.get("Raw_Language_ID") or "").strip()
            if bl and rl:
                blind_leaf_id_map[bl] = rl
    true_to_blind_leaf_map: dict[str, str] = {v: k for k, v in blind_leaf_id_map.items()}

    forms_loans_by_blind_fid: dict[str, dict[str, str]] = {
        str(r["Form_ID"]): r for r in forms_loans_rows if r.get("Form_ID")
    }

    # Resolve Newick string
    newick_path = root / "tree.nwk"
    truth_newick_path = truth_dir / "tree.nwk"
    if newick_path.is_file():
        newick_str = newick_path.read_text(encoding="utf-8").strip()
    elif truth_newick_path.is_file():
        newick_str = truth_newick_path.read_text(encoding="utf-8").strip()
    elif proto_lexicons.get("newick"):
        newick_str = str(proto_lexicons["newick"]).strip()
    elif trees_rows and trees_rows[0].get("Newick"):
        newick_str = str(trees_rows[0]["Newick"]).strip()
    else:
        raise FileNotFoundError(f"No tree.nwk or Newick string found in {root}")

    tree = parse_newick_tree(newick_str)
    node_by_id = {n["id"]: n for n in tree["nodes"]}
    branch_by_id = {b["id"]: b for b in tree["branches"]}

    # Enrich tree nodes with geography, inventories, tone realizations
    geo_by_node: dict[str, dict[str, Any]] = {}
    max_geo_dist = 0.0
    island_jump_count = 0
    for g in proto_lexicons.get("node_geographies") or []:
        nid = str(g["node_id"])
        x = float(g.get("x", 0.0))
        y = float(g.get("y", 0.0))
        dist = math.hypot(x, y)
        if dist > max_geo_dist:
            max_geo_dist = dist
        ij = bool(g.get("island_jump", False))
        if ij:
            island_jump_count += 1
        geo_by_node[nid] = {
            "x": round(x, 4),
            "y": round(y, 4),
            "isolation": _round_opt(g.get("isolation_score"), 4) or 0.0,
            "rate_mult": _round_opt(g.get("branch_rate_multiplier"), 4) or 1.0,
            "island_jump": ij,
            "prestige_score": _round_opt(g.get("prestige_score"), 4),
        }

    inventories: dict[str, list[str]] = {}
    for k, v in (proto_lexicons.get("node_inventories") or {}).items():
        if isinstance(v, Mapping):
            raw_segs = v.get("phonemes") or v.get("segments") or v.get("inventory") or []
            inventories[str(k)] = [str(tok) for tok in raw_segs]
        else:
            inventories[str(k)] = [str(tok) for tok in (v or ())]

    tone_realizations: dict[str, dict[str, str]] = {
        str(k): {str(tk): str(tv) for tk, tv in v.items()}
        for k, v in (proto_lexicons.get("node_tone_realizations") or {}).items()
        if v
    }
    raw_attested_tone_cats: dict[str, list[str]] = {}
    for k, v in (proto_lexicons.get("node_attested_tone_categories") or {}).items():
        if isinstance(v, (list, tuple)):
            cats = [str(c).strip() for c in v if str(c).strip()]
            if cats:
                raw_attested_tone_cats[str(k)] = cats
    raw_tone_constraint_configs: dict[str, Mapping[str, Any]] = {
        str(k): v
        for k, v in (proto_lexicons.get("node_tone_constraint_configs") or {}).items()
        if isinstance(v, Mapping)
    }

    # WALS rare typological tail telemetry (truth/typology_tail_events.json, v21+)
    typology_tail_events: list[dict[str, Any]] = []
    branch_tail_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw_te in typology_tail_file.get("events") or []:
        if not isinstance(raw_te, Mapping):
            continue
        te_tag = str(raw_te.get("tag") or "").strip()
        if not te_tag:
            continue
        te_bid = str(raw_te.get("branch_id") or "").strip()
        te_nid = str(raw_te.get("node_id") or "").strip() or (
            te_bid.split("->", 1)[1] if "->" in te_bid else ""
        )
        raw_mult = raw_te.get("multiplier") if raw_te.get("multiplier") is not None else raw_te.get("mult")
        te_mult = _round_opt(raw_mult, 4)
        te_rule_ids = [str(r).strip() for r in (raw_te.get("rule_ids") or ()) if str(r).strip()]
        te_rule_id = str(raw_te.get("rule_id") or "").strip() or (te_rule_ids[-1] if te_rule_ids else None)
        te_leaves = [
            blind_leaf_id_map.get(str(lid).strip(), str(lid).strip())
            for lid in (raw_te.get("leaf_ids") or ())
            if str(lid).strip()
        ]
        te_rec: dict[str, Any] = {
            "branch_id": te_bid,
            "node_id": te_nid,
            "tag": te_tag,
            "multiplier": te_mult,
            "rule_id": te_rule_id,
        }
        if te_rule_ids:
            te_rec["rule_count"] = len(te_rule_ids)
        if te_leaves:
            te_rec["leaf_ids"] = te_leaves
        if raw_te.get("pre_count") is not None and raw_te.get("post_count") is not None:
            try:
                te_rec["pre_count"] = int(raw_te["pre_count"])
                te_rec["post_count"] = int(raw_te["post_count"])
            except (TypeError, ValueError):
                pass
        typology_tail_events.append(te_rec)
        if te_bid:
            branch_tail_events[te_bid].append(te_rec)

    leaf_tail_tags: dict[str, list[str]] = {}
    for raw_lid, raw_tags in (typology_tail_file.get("leaf_tail_tags") or {}).items():
        lid = blind_leaf_id_map.get(str(raw_lid).strip(), str(raw_lid).strip())
        if not lid:
            continue
        tags_list: list[str] = []
        if isinstance(raw_tags, (list, tuple, set)):
            for t in raw_tags:
                ts = str(t).strip()
                if ts and ts not in tags_list:
                    tags_list.append(ts)
        if tags_list:
            leaf_tail_tags[lid] = tags_list

    node_stress_systems: dict[str, str] = {
        str(k): str(v).strip()
        for k, v in (proto_lexicons.get("node_stress_systems") or {}).items()
        if v not in (None, "")
    }
    leaf_stress_transcribed: dict[str, bool] = {
        str(k): bool(v)
        for k, v in (proto_lexicons.get("leaf_stress_transcribed") or {}).items()
        if k not in (None, "")
    }
    node_syllable_grammars: dict[str, dict[str, Any]] = {}
    for k, raw_sg in (proto_lexicons.get("node_syllable_grammars") or {}).items():
        if isinstance(raw_sg, Mapping) and ("max_onset" in raw_sg or "max_coda" in raw_sg):
            try:
                mo = int(raw_sg.get("max_onset", 2))
                mc = int(raw_sg.get("max_coda", 2))
            except (TypeError, ValueError):
                continue
            sg_out: dict[str, Any] = {
                "max_onset": mo,
                "max_coda": mc,
                "label": _format_syllable_template_label(mo, mc),
            }
            if "allow_initial_geminates" in raw_sg:
                sg_out["allow_initial_geminates"] = bool(raw_sg["allow_initial_geminates"])
            if "allow_medial_glide" in raw_sg:
                sg_out["allow_medial_glide"] = bool(raw_sg["allow_medial_glide"])
            node_syllable_grammars[str(k)] = sg_out
    node_marginal_inventories: dict[str, list[str]] = {}
    for k, raw_m in (proto_lexicons.get("node_marginal_inventories") or {}).items():
        m_list = _parse_marginal_segments(raw_m)
        if m_list:
            node_marginal_inventories[str(k)] = m_list

    # Propagate island-resident status down the tree while keeping branch["island_jump"]
    # strictly for the jump branch itself.
    is_island_cache: dict[str, bool] = {}

    def _compute_is_island(nid: str) -> bool:
        if nid in is_island_cache:
            return is_island_cache[nid]
        nrec = node_by_id.get(nid)
        if not nrec:
            is_island_cache[nid] = False
            return False
        geo = geo_by_node.get(nid)
        branch_jump = bool(geo.get("island_jump", False)) if geo else False
        pid = nrec.get("parent_id")
        parent_island = _compute_is_island(pid) if pid else False
        val = bool(branch_jump or parent_island)
        is_island_cache[nid] = val
        return val

    family_tone_meta: dict[str, str] = {}
    for node in tree["nodes"]:
        nid = node["id"]
        if node.get("is_leaf") and nid in true_to_blind_leaf_map:
            node["blind_id"] = true_to_blind_leaf_map[nid]
        geo = geo_by_node.get(nid)
        if geo:
            node["geo"] = geo
        node["is_island"] = _compute_is_island(nid)
        node["inventory"] = inventories.get(nid, [])
        if nid in node_marginal_inventories:
            node["marginal_inventory"] = node_marginal_inventories[nid]
        if nid in node_stress_systems:
            node["stress_system"] = node_stress_systems[nid]
        if node.get("is_leaf") and nid in leaf_stress_transcribed:
            node["stress_transcribed"] = leaf_stress_transcribed[nid]
        if nid in node_syllable_grammars:
            node["syllable_grammar"] = node_syllable_grammars[nid]
        node["tones"] = tone_realizations.get(nid, {})
        if nid in leaf_tail_tags:
            node["tail_tags"] = leaf_tail_tags[nid]
        tmeta = _extract_node_tone_meta(nid, proto_lexicons, manifest)
        node_attested_raw = raw_attested_tone_cats.get(nid) or []
        node_cfg = raw_tone_constraint_configs.get(nid) or {}
        checked_cat_set = {
            str(c).strip()
            for c in (node_cfg.get("checked_tone_categories") or ())
            if str(c).strip()
        }
        node_is_tonal = (
            bool(node["tones"])
            or bool(node_attested_raw)
            or (tmeta.get("tone_regime") not in (None, "", "atonal"))
        )
        if node_is_tonal:
            if tmeta.get("tone_regime") not in (None, "", "atonal"):
                node["tone_regime"] = tmeta["tone_regime"]
            if tmeta.get("tone_domain") not in (None, "", "none"):
                node["tone_domain"] = tmeta["tone_domain"]
            if node_attested_raw:
                node["attested_tone_categories"] = [
                    {
                        "category": cat,
                        "chao": node["tones"].get(cat, ""),
                        **({"checked": True} if cat in checked_cat_set else {}),
                    }
                    for cat in node_attested_raw
                ]
            if tmeta:
                node["tone_meta"] = tmeta
                for mk, mv in tmeta.items():
                    if mk == "tone_regime":
                        _rank = {"atonal": 0, "simple": 1, "complex": 2}
                        cur = family_tone_meta.get(mk)
                        if cur is None or _rank.get(mv, 0) > _rank.get(cur, 0):
                            family_tone_meta[mk] = mv
                    elif mk not in family_tone_meta or family_tone_meta[mk] in ("none", "atonal", ""):
                        if mv not in ("none", "atonal", "") or mk not in family_tone_meta:
                            family_tone_meta[mk] = mv

    # Phoneme classes
    phoneme_classes = [
        {
            "class_id": str(c["class_id"]),
            "members": [str(m) for m in (c.get("members") or [])],
            "features": [str(f) for f in (c.get("features") or [])],
            "description": c.get("description"),
        }
        for c in (phoneme_classes_file.get("classes") or [])
    ]

    # Index exact v2/v21 rule extensions (truth/rule_extensions.json) when available
    rext_by_branch_rule: dict[tuple[str, str], dict[str, Any]] = {}
    rext_by_rule: dict[str, dict[str, Any]] = {}
    for rext in rule_extensions_file.get("rule_extensions") or []:
        rbid = str(rext.get("branch_id") or "")
        rrid = str(rext.get("rule_id") or "")
        if not rrid:
            continue
        triples = rext.get("extension_triples") or []
        aff_cids = rext.get("affected_concept_ids") or []
        concept_count = (
            len({str(c) for c in aff_cids if c})
            if aff_cids
            else len({str(t[0]) for t in triples if isinstance(t, (list, tuple)) and len(t) >= 3})
        )
        has_citation_scope = (
            "citation_extension_triples" in rext or "citation_affected_concept_ids" in rext
        )
        cit_triples = rext.get("citation_extension_triples") or []
        cit_aff_cids = rext.get("citation_affected_concept_ids") or []
        sample_source = cit_triples if (has_citation_scope and cit_triples) else triples
        ext_rec: dict[str, Any] = {
            "operation": str(rext.get("operation") or ""),
            "firing_count": len(triples),
            "concept_count": concept_count,
            "samples": _select_rule_extension_samples(sample_source, max_samples=_MAX_RULE_EXTENSION_SAMPLES),
        }
        if has_citation_scope:
            cit_firing_count = len(cit_triples)
            cit_concept_count = (
                len({str(c) for c in cit_aff_cids if c})
                if cit_aff_cids
                else len({str(t[0]) for t in cit_triples if isinstance(t, (list, tuple)) and len(t) >= 3})
            )
            ext_rec["citation_firing_count"] = cit_firing_count
            ext_rec["citation_concept_count"] = cit_concept_count
            ext_rec["samples_scope"] = "citation" if cit_triples else ("full" if triples else "none")
            ext_rec["paradigm_only"] = len(triples) > 0 and cit_firing_count == 0
        rext_by_branch_rule[(rbid, rrid)] = ext_rec
        rext_by_rule.setdefault(rrid, ext_rec)

    # Branch rules
    rules_by_branch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rule_dsl_by_id: dict[str, str] = {}
    rule_by_id: dict[str, dict[str, Any]] = {}
    all_rules_raw = branch_rules_file.get("rules") or []
    for r in all_rules_raw:
        bid = str(r["branch_id"])
        rid = str(r["rule_id"])
        dsl = str(r["dsl_projection"])
        rule_dsl_by_id[rid] = dsl
        areal_src_bid = str(r["areal_source_branch_id"]) if r.get("areal_source_branch_id") else None
        areal_src_rid = str(r["areal_source_rule_id"]) if r.get("areal_source_rule_id") else None
        linkage_gid = str(r["linkage_group_id"]) if r.get("linkage_group_id") else None
        linkage_orig_bid = str(r["linkage_origin_branch_id"]) if r.get("linkage_origin_branch_id") else None
        rule_rec: dict[str, Any] = {
            "rule_id": rid,
            "step_order": int(r["step_order"]),
            "time_ky": _round_opt(r.get("time_from_root_ky"), 4) or 0.0,
            "family": str(r["rule_family"]),
            "dsl": dsl,
            "target": dict(r.get("target_predicate") or {}),
            "delta": dict(r.get("feature_delta") or {}),
            "left": dict(r.get("left_context_predicate") or {}),
            "right": dict(r.get("right_context_predicate") or {}),
            "pos": str(r.get("syllable_position", "any")),
            "classes": [str(c) for c in (r.get("referenced_class_ids") or [])],
            "affected": int(r.get("affected_form_count", 0)),
            "merger": bool(r.get("caused_merger", False)),
            "split": bool(r.get("caused_split", False)),
            "tonogenesis": bool(r.get("caused_tonogenesis", False)),
            "areal_source_branch_id": areal_src_bid,
            "areal_source_rule_id": areal_src_rid,
            "linkage_group_id": linkage_gid,
            "linkage_origin_branch_id": linkage_orig_bid,
        }
        if areal_src_bid:
            rule_rec["areal_label"] = f"Sprachbund ← {areal_src_bid}"
        if linkage_orig_bid or linkage_gid:
            rule_rec["linkage_label"] = f"Linkage ↔ {linkage_orig_bid or linkage_gid}"
        matched_ext = rext_by_branch_rule.get((bid, rid)) or rext_by_rule.get(rid)
        if matched_ext is not None:
            rule_rec["extension"] = matched_ext
        rule_by_id[rid] = rule_rec
        rules_by_branch[bid].append(rule_rec)
    for bid in rules_by_branch:
        rules_by_branch[bid].sort(key=lambda item: (item["step_order"], item["time_ky"], item["rule_id"]))

    # Concepts list
    concept_order: list[str] = []
    concept_meta: dict[str, dict[str, Any]] = {}
    for row in parameters_rows:
        cid = str(row["ID"])
        cname = str(row.get("Name") or cid)
        concept_order.append(cid)
        concept_meta[cid] = {
            "id": cid,
            "name": cname,
            "debug_gloss": cname if cname != cid else None,
            "has_loan": False,
            "has_sem_shift": False,
            "has_compound": False,
            "has_noise": False,
            "has_paradigm": False,
            "root_etymon_id": None,
            "root_blind_cog_id": None,
        }
    known_concepts = set(concept_order)

    # Blind <-> Truth maps
    blind_to_raw_cog: dict[str, str] = {
        str(k): str(v) for k, v in (proto_lexicons.get("blind_cognateset_map") or {}).items()
    }
    raw_to_blind_cog: dict[str, str] = {v: k for k, v in blind_to_raw_cog.items()}
    blind_to_raw_form: dict[str, str] = {
        str(k): str(v) for k, v in (proto_lexicons.get("blind_form_id_map") or {}).items()
    }

    # Events + loans + per-form event badges
    events_compact: list[dict[str, Any]] = []
    event_time_by_id: dict[str, tuple[float, int, str | None, str]] = {}
    event_details_by_id: dict[str, dict[str, Any]] = {}
    loans_list: list[dict[str, Any]] = []
    branch_event_counts: dict[str, int] = defaultdict(int)
    branch_loan_counts: dict[str, int] = defaultdict(int)
    branch_cell_gain_counts: dict[str, int] = defaultdict(int)
    branch_cell_loss_counts: dict[str, int] = defaultdict(int)
    branch_class_split_counts: dict[str, int] = defaultdict(int)
    branch_cells_gained: dict[str, int] = defaultdict(int)
    branch_cells_lost: dict[str, int] = defaultdict(int)
    branch_prosody_shifts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_feature_gains = 0
    total_feature_losses = 0
    total_class_splits = 0
    node_pos_ei: dict[tuple[str, str], dict[str, float | None]] = {}
    form_badges_by_truth_id: dict[str, set[str]] = defaultdict(set)
    form_loan_meta_by_truth_id: dict[str, dict[str, Any]] = {}
    node_concept_badges: dict[tuple[str, str], set[str]] = defaultdict(set)
    paradigm_node_concept_badges: dict[tuple[str, str], set[str]] = defaultdict(set)

    for ev in events_file.get("events") or []:
        eid = str(ev["event_id"])
        bid = str(ev["branch_id"])
        kind = str(ev["event_kind"])
        time_ky = _round_opt(ev.get("time_from_root_ky"), 4) or 0.0
        step_order = int(ev.get("step_order", 0))
        rid = ev.get("rule_id")
        donor = ev.get("donor_node_id")
        details = dict(ev.get("details") or {})
        raw_concepts = [str(c) for c in (ev.get("affected_concept_ids") or [])]
        core_concepts = [c for c in raw_concepts if c in known_concepts]
        raw_forms = [str(f) for f in (ev.get("affected_form_ids") or [])]

        event_time_by_id[eid] = (time_ky, step_order, str(rid) if rid else None, kind.lower())
        event_details_by_id[eid] = details
        branch_event_counts[bid] += 1

        # Determine recipient node from branch_id
        recipient = bid.split("->", 1)[1] if "->" in bid else bid

        # Keep core events + all phonological/tonal/prosodic/borrowing/morphology branch events
        kind_lower = kind.lower()
        op_lower = str(details.get("operation") or details.get("kind") or "").strip().lower()
        keep_event = bool(core_concepts) or kind_lower in (
            "sound_change",
            "tonogenesis",
            "tone_drift",
            "tone_loss",
            "prosody_shift",
            "borrowing",
            "morphology",
        )
        if keep_event:
            ev_rec: dict[str, Any] = {
                "event_id": eid,
                "branch_id": bid,
                "step_order": step_order,
                "time_ky": time_ky,
                "kind": kind,
                "rule_id": str(rid) if rid else None,
                "donor_node_id": str(donor) if donor else None,
                "concepts": core_concepts[:12],
                "num_concepts": len(core_concepts),
                "details": details,
            }
            if kind_lower == "prosody_shift":
                ps_summary = _format_prosody_shift_summary(details)
                ev_rec["summary"] = ps_summary
                branch_prosody_shifts[bid].append(
                    {
                        "event_id": eid,
                        "time_ky": time_ky,
                        "reason": str(details.get("reason") or ""),
                        "summary": ps_summary,
                        "num_concepts": len(core_concepts),
                    }
                )
            elif kind_lower == "morphology" and op_lower:
                ev_rec["operation"] = op_lower
                if op_lower in ("paradigm_feature_gain", "paradigm_feature_loss", "paradigm_class_split"):
                    ev_rec["summary"] = _format_paradigm_evolution_summary(op_lower, details)
                elif op_lower == "analogical_leveling":
                    mult = _extract_cell_pressure_multiplier(details)
                    if mult is not None:
                        ev_rec["cell_pressure_multiplier"] = mult
            events_compact.append(ev_rec)

        if kind == "borrowing" and core_concepts:
            branch_loan_counts[bid] += 1
            loans_list.append(
                {
                    "event_id": eid,
                    "branch_id": bid,
                    "recipient_node_id": recipient,
                    "donor_node_id": str(donor) if donor else None,
                    "time_ky": time_ky,
                    "concepts": core_concepts,
                    "details": details,
                }
            )
            loan_prov = _extract_loan_provenance(details)
            for cid in core_concepts:
                concept_meta[cid]["has_loan"] = True
                node_concept_badges[(recipient, cid)].add("LOAN")
            for fid in raw_forms:
                form_badges_by_truth_id[fid].add("LOAN")
                meta_rec: dict[str, Any] = {
                    "loan_event_id": eid,
                    "loan_donor_node_id": str(donor) if donor else None,
                }
                if loan_prov["wanderwort_chain_id"] or loan_prov["wanderwort_hop"] > 0 or loan_prov["imported_marginal_segments"] or loan_prov["phonotactic_repairs"] > 0:
                    meta_rec.update(
                        {
                            "wanderwort_chain_id": loan_prov["wanderwort_chain_id"],
                            "wanderwort_hop": loan_prov["wanderwort_hop"],
                            "phonotactic_repairs": loan_prov["phonotactic_repairs"],
                            "repair_strategy": loan_prov["repair_strategy"],
                            "imported_marginal_segments": loan_prov["imported_marginal_segments"],
                        }
                    )
                form_loan_meta_by_truth_id[fid] = meta_rec

        elif kind == "semantic_shift" and core_concepts:
            subtype = str(details.get("mechanism") or details.get("shift_type") or "")
            for cid in core_concepts:
                concept_meta[cid]["has_sem_shift"] = True
                node_concept_badges[(recipient, cid)].add("SEM_SHIFT")
                if "compound" in subtype.lower():
                    concept_meta[cid]["has_compound"] = True
                    node_concept_badges[(recipient, cid)].add("COMPOUND")
            for fid in raw_forms:
                form_badges_by_truth_id[fid].add("SEM_SHIFT")

        elif kind == "noise" and core_concepts:
            for cid in core_concepts:
                concept_meta[cid]["has_noise"] = True
                node_concept_badges[(recipient, cid)].add("NOISE")
            for fid in raw_forms:
                form_badges_by_truth_id[fid].add("NOISE")

        elif kind == "morphology":
            pos_ev = str(details.get("pos") or "").strip().lower()
            if op_lower == "paradigm_feature_gain":
                branch_cell_gain_counts[bid] += 1
                total_feature_gains += 1
                added_list = _parse_cell_id_list(details.get("added_cells"))
                delta_n = len(added_list)
                if delta_n == 0 and details.get("cells_before") is not None and details.get("cells_after") is not None:
                    try:
                        delta_n = max(0, int(details["cells_after"]) - int(details["cells_before"]))
                    except (TypeError, ValueError):
                        delta_n = 0
                branch_cells_gained[bid] += delta_n
                if pos_ev and (details.get("e_score") is not None or details.get("i_score") is not None):
                    node_pos_ei[(recipient, pos_ev)] = {
                        "e_score": _round_opt(details.get("e_score"), 3),
                        "i_score": _round_opt(details.get("i_score"), 3),
                    }
                for cid in core_concepts:
                    paradigm_node_concept_badges[(recipient, cid)].add("CELL_GAIN")
                    node_concept_badges[(recipient, cid)].add("CELL_GAIN")
            elif op_lower == "paradigm_feature_loss":
                branch_cell_loss_counts[bid] += 1
                total_feature_losses += 1
                removed_list = _parse_cell_id_list(details.get("removed_cells"))
                delta_n = len(removed_list)
                if delta_n == 0 and details.get("cells_before") is not None and details.get("cells_after") is not None:
                    try:
                        delta_n = max(0, int(details["cells_before"]) - int(details["cells_after"]))
                    except (TypeError, ValueError):
                        delta_n = 0
                branch_cells_lost[bid] += delta_n
                if pos_ev and (details.get("e_score") is not None or details.get("i_score") is not None):
                    node_pos_ei[(recipient, pos_ev)] = {
                        "e_score": _round_opt(details.get("e_score"), 3),
                        "i_score": _round_opt(details.get("i_score"), 3),
                    }
                for cid in core_concepts:
                    paradigm_node_concept_badges[(recipient, cid)].add("CELL_LOSS")
                    node_concept_badges[(recipient, cid)].add("CELL_LOSS")
            elif op_lower == "paradigm_class_split":
                branch_class_split_counts[bid] += 1
                total_class_splits += 1
                if pos_ev and (details.get("e_score") is not None or details.get("i_score") is not None):
                    node_pos_ei[(recipient, pos_ev)] = {
                        "e_score": _round_opt(details.get("e_score"), 3),
                        "i_score": _round_opt(details.get("i_score"), 3),
                    }
                for cid in core_concepts:
                    paradigm_node_concept_badges[(recipient, cid)].add("CLASS_SPLIT")
                    node_concept_badges[(recipient, cid)].add("CLASS_SPLIT")
            else:
                for cid in core_concepts:
                    if "analog" in op_lower or "level" in op_lower:
                        paradigm_node_concept_badges[(recipient, cid)].add("ANALOGY")
                        node_concept_badges[(recipient, cid)].add("ANALOGY")
                    elif "citation" in op_lower:
                        paradigm_node_concept_badges[(recipient, cid)].add("CITATION_SHIFT")
                        node_concept_badges[(recipient, cid)].add("CITATION_SHIFT")
                    elif "compound" in op_lower or "fusion" in op_lower:
                        concept_meta[cid]["has_compound"] = True
                        node_concept_badges[(recipient, cid)].add("COMPOUND")

    # Enrich branches with rule/event/loan/paradigm-evolution counts & geography rate
    for branch in tree["branches"]:
        bid = branch["id"]
        child_geo = geo_by_node.get(branch["child_id"], {})
        branch["rule_count"] = len(rules_by_branch.get(bid, ()))
        branch["event_count"] = branch_event_counts.get(bid, 0)
        branch["loan_count"] = branch_loan_counts.get(bid, 0)
        branch["paradigm_feature_gains"] = branch_cell_gain_counts.get(bid, 0)
        branch["paradigm_feature_losses"] = branch_cell_loss_counts.get(bid, 0)
        branch["paradigm_class_splits"] = branch_class_split_counts.get(bid, 0)
        branch["paradigm_cells_gained"] = branch_cells_gained.get(bid, 0)
        branch["paradigm_cells_lost"] = branch_cells_lost.get(bid, 0)
        ps_list = branch_prosody_shifts.get(bid) or []
        branch["prosody_shift_count"] = len(ps_list)
        if ps_list:
            branch["prosody_shifts"] = ps_list
        te_list = branch_tail_events.get(bid) or []
        if te_list:
            branch["tail_event_count"] = len(te_list)
            branch["tail_events"] = te_list
        branch["rate_mult"] = child_geo.get("rate_mult", 1.0)
        branch["island_jump"] = bool(child_geo.get("island_jump", False))

    # Extract paradigms (compacted) & capture exact leaf morpheme-slice roles for citation forms
    morphology_profile = str(paradigms_file.get("morphology_profile") or "unknown")
    paradigms_by_concept: dict[str, dict[str, Any]] = {}
    leaf_truth_slice_roles: dict[tuple[str, str], dict[tuple[int, int], str]] = {}

    for p in paradigms_file.get("paradigms") or []:
        cid = str(p["concept_id"])
        if cid not in known_concepts:
            continue
        vid = str(p["variety_id"])
        cit_cell = str(p["citation_cell_id"])
        pos_val = str(p.get("pos", "noun"))
        stem_ety = str(p.get("stem_etymon_id", ""))
        concept_meta[cid]["has_paradigm"] = True

        entry = paradigms_by_concept.setdefault(
            cid,
            {
                "pos": pos_val,
                "stem_etymon_id": stem_ety,
                "stem_blind_cog_id": raw_to_blind_cog.get(stem_ety, stem_ety),
                "cells_order": [],
                "by_node": {},
            },
        )
        cells_map: dict[str, dict[str, Any]] = {}
        vid_node = node_by_id.get(vid)
        vid_is_leaf = bool(vid_node and vid_node.get("is_leaf"))
        include_par_stress = (
            bool(leaf_stress_transcribed.get(vid, False))
            if vid_is_leaf
            else True
        )
        for cell in p.get("cells") or []:
            cell_id = str(cell["cell_id"])
            if cell_id not in entry["cells_order"]:
                entry["cells_order"].append(cell_id)
            wf_compact = _compact_paradigm_wordform(cell["form"], include_stress=include_par_stress)
            cell_rec: dict[str, Any] = {
                "form": wf_compact["form"],
                "tokens": wf_compact["tokens"],
                "slices": wf_compact["slices"],
                "is_citation": bool(cell.get("is_citation", cell_id == cit_cell)),
                "features": [str(f) for f in (cell.get("features") or [])],
            }
            if "stressed_token_index" in wf_compact:
                cell_rec["stressed_token_index"] = wf_compact["stressed_token_index"]
                cell_rec["stress_marked_form"] = wf_compact["stress_marked_form"]
                if "stressed_vowel_index" in wf_compact:
                    cell_rec["stressed_vowel_index"] = wf_compact["stressed_vowel_index"]
            cells_map[cell_id] = cell_rec
            if cell_id == cit_cell:
                leaf_truth_slice_roles[(vid, cid)] = {
                    (s["start"], s["end"]): s["role"] for s in wf_compact["slices"]
                }

        class_id = str(p.get("class_id") or "default").strip() or "default"
        entry["by_node"][vid] = {
            "citation_cell_id": cit_cell,
            "class_id": class_id,
            "cells": cells_map,
            "badges": sorted(paradigm_node_concept_badges.get((vid, cid), set())),
        }

    # Blind-bundle fallback: populate paradigms_by_concept from cldf/paradigms.csv when truth/paradigms.json is absent
    if not paradigms_by_concept and cldf_paradigms_rows:
        grouped_cldf_par: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for row in cldf_paradigms_rows:
            cid = str(row.get("Parameter_ID") or "")
            raw_vid = str(row.get("Language_ID") or "")
            vid = blind_leaf_id_map.get(raw_vid, raw_vid)
            if cid not in known_concepts or not vid:
                continue
            grouped_cldf_par[(cid, vid)].append(row)

        for (cid, vid), rows in grouped_cldf_par.items():
            concept_meta[cid]["has_paradigm"] = True
            cit_row = next(
                (r for r in rows if str(r.get("Is_Citation", "false")).strip().lower() == "true"),
                rows[0],
            )
            cit_cell = str(cit_row.get("Cell_ID") or "")
            cit_tokens = tuple(tok for tok in str(cit_row.get("Segments", "")).split() if tok and not is_boundary_token(tok))
            ety_col = str(cit_row.get("Etymon_ID") or "")
            raw_ety = blind_to_raw_cog.get(ety_col, ety_col)
            blind_cog = raw_to_blind_cog.get(raw_ety, ety_col)

            entry = paradigms_by_concept.setdefault(
                cid,
                {
                    "pos": "unknown",
                    "stem_etymon_id": raw_ety,
                    "stem_blind_cog_id": blind_cog,
                    "cells_order": [],
                    "by_node": {},
                },
            )
            cells_map = {}
            for row in rows:
                cell_id = str(row.get("Cell_ID") or "")
                if not cell_id:
                    continue
                if cell_id not in entry["cells_order"]:
                    entry["cells_order"].append(cell_id)
                tokens = [tok for tok in str(row.get("Segments", "")).split() if tok]
                surface = str(row.get("Form") or "".join(t for t in tokens if not is_boundary_token(t)))
                is_cit = str(row.get("Is_Citation", "false")).strip().lower() == "true" or cell_id == cit_cell
                row_ety_col = str(row.get("Etymon_ID") or ety_col)
                row_raw_ety = blind_to_raw_cog.get(row_ety_col, row_ety_col)
                cell_slices = _slices_from_blind_paradigm_tokens(
                    tokens,
                    row_raw_ety,
                    citation_stem_tokens=cit_tokens if not is_cit else None,
                )
                cell_rec_blind: dict[str, Any] = {
                    "form": surface,
                    "tokens": tokens,
                    "slices": cell_slices,
                    "is_citation": is_cit,
                    "features": [],
                }
                blind_st_idx = _find_marked_stress_token_index(tokens)
                if blind_st_idx is not None:
                    cell_rec_blind["stressed_token_index"] = blind_st_idx
                cells_map[cell_id] = cell_rec_blind
            class_id = str(cit_row.get("Class_ID") or cit_row.get("class_id") or "default").strip() or "default"
            entry["by_node"][vid] = {
                "citation_cell_id": cit_cell,
                "class_id": class_id,
                "cells": cells_map,
                "badges": sorted(paradigm_node_concept_badges.get((vid, cid), set())),
            }

    # Canonicalize cells_order, attach per-node num_cells / cell_delta / POS-level E & I scores,
    # and compute per-concept and family-level paradigm cell-count spans.
    root_id = tree["root_id"]
    pos_node_classes: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pos_node_allomorphy: dict[tuple[str, str], list[int]] = defaultdict(list)

    for cid, entry in paradigms_by_concept.items():
        pos_key = str(entry.get("pos") or "unknown").strip().lower()
        entry["cells_order"] = _sort_paradigm_cells_order(entry.get("cells_order") or (), pos_key)
        by_node = entry.get("by_node") or {}
        for vid, ndata in by_node.items():
            cells_d = ndata.get("cells") or {}
            ndata["num_cells"] = len(cells_d)
            cls_key = str(ndata.get("class_id") or "default")
            pos_node_classes[(vid, pos_key)][cls_key] += 1
            if len(cells_d) >= 2:
                root_stems: set[tuple[str, ...]] = set()
                for c_obj in cells_d.values():
                    toks = c_obj.get("tokens") or ()
                    r_sl = next((sl for sl in (c_obj.get("slices") or ()) if sl.get("role") == "root"), None)
                    if r_sl and toks:
                        s_i = max(0, int(r_sl["start"]) - 1)
                        e_i = min(len(toks), int(r_sl["end"]))
                        seg = tuple(t for t in toks[s_i:e_i] if not is_chao_tone_token(t) and not is_boundary_token(t))
                        if seg:
                            root_stems.add(seg)
                pos_node_allomorphy[(vid, pos_key)].append(1 if len(root_stems) > 1 else 0)

    computed_pos_i: dict[tuple[str, str], float] = {}
    for key, cls_counts in pos_node_classes.items():
        total_n = sum(cls_counts.values())
        if len(cls_counts) > 1 and total_n > 0:
            cls_ent = -sum((cnt / float(total_n)) * math.log(cnt / float(total_n)) for cnt in cls_counts.values() if cnt > 0)
        else:
            cls_ent = 0.0
        allo_flags = pos_node_allomorphy.get(key) or []
        allo_rate = (sum(allo_flags) / float(len(allo_flags))) if allo_flags else 0.0
        computed_pos_i[key] = round(
            0.55 * (cls_ent / math.log(3.0)) + 0.45 * min(1.0, allo_rate / 0.40),
            3,
        )

    for cid, entry in paradigms_by_concept.items():
        pos_key = str(entry.get("pos") or "unknown").strip().lower()
        by_node = entry.get("by_node") or {}
        root_cells: int | None = None
        if root_id in by_node:
            root_cells = int(by_node[root_id]["num_cells"])
        elif by_node:
            shallowest = min(
                (n for n in tree["nodes"] if n["id"] in by_node and not n.get("is_leaf")),
                key=lambda n: (int(n.get("depth", 999)), str(n["id"])),
                default=None,
            )
            if shallowest is not None:
                root_cells = int(by_node[shallowest["id"]]["num_cells"])

        node_counts: list[int] = []
        for vid, ndata in by_node.items():
            nc = int(ndata["num_cells"])
            node_counts.append(nc)
            ndata["cell_delta"] = (nc - root_cells) if root_cells is not None else 0
            ev_ei = node_pos_ei.get((vid, pos_key))
            if ev_ei and ev_ei.get("e_score") is not None:
                ndata["e_score"] = ev_ei["e_score"]
            else:
                ndata["e_score"] = round(max(0.0, (nc - 2) / 6.0), 3)
            if ev_ei and ev_ei.get("i_score") is not None:
                ndata["i_score"] = ev_ei["i_score"]
            elif (vid, pos_key) in computed_pos_i:
                ndata["i_score"] = computed_pos_i[(vid, pos_key)]

        if node_counts:
            entry["cell_count_min"] = min(node_counts)
            entry["cell_count_max"] = max(node_counts)
        else:
            entry["cell_count_min"] = 0
            entry["cell_count_max"] = 0

    nv_cell_counts = [
        int(ndata["num_cells"])
        for entry in paradigms_by_concept.values()
        if str(entry.get("pos") or "").strip().lower() in ("noun", "verb")
        for ndata in (entry.get("by_node") or {}).values()
    ]
    all_par_cell_counts = nv_cell_counts or [
        int(ndata["num_cells"])
        for entry in paradigms_by_concept.values()
        for ndata in (entry.get("by_node") or {}).values()
    ]
    paradigm_cell_min = min(all_par_cell_counts) if all_par_cell_counts else None
    paradigm_cell_max = max(all_par_cell_counts) if all_par_cell_counts else None

    # Index tie_alternatives from proto_forms.validity_by_view
    tie_alts_by_key: dict[tuple[str, str, str, str], list[str]] = {}

    # Forms per concept × node (internal proto-forms + CLDF leaf forms)
    forms_by_concept: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: defaultdict(list) for cid in concept_order
    }

    for pf in proto_lexicons.get("proto_forms") or []:
        cid = str(pf["concept_id"])
        if cid not in known_concepts:
            continue
        nid = str(pf["node_id"])
        fid = str(pf["form_id"])
        tokens = [str(t) for t in (pf.get("tokens") or [])]
        etymon = str(pf["etymon_id"])
        blind_cog = raw_to_blind_cog.get(etymon, etymon)
        slices = [
            {
                "start": int(sl["start_index"]),
                "end": int(sl["end_index"]),
                "role": str(sl.get("role", "root")),
                "etymon": str(sl["etymon_id"]),
                "blind_cog": raw_to_blind_cog.get(str(sl["etymon_id"]), str(sl["etymon_id"])),
                "doubt": False,
            }
            for sl in (pf.get("morpheme_slices") or [])
        ]
        if nid == root_id and concept_meta[cid]["root_etymon_id"] is None:
            concept_meta[cid]["root_etymon_id"] = etymon
            concept_meta[cid]["root_blind_cog_id"] = blind_cog

        badges = sorted(form_badges_by_truth_id.get(fid, set()) | node_concept_badges.get((nid, cid), set()))
        if any(sl["role"] == "compound_stem" for sl in slices) or "+" in tokens:
            concept_meta[cid]["has_compound"] = True
            if "COMPOUND" not in badges:
                badges.append("COMPOUND")

        proto_entry: dict[str, Any] = {
            "form_id": fid,
            "truth_form_id": fid,
            "node_id": nid,
            "is_leaf": False,
            "form": "".join(tok for tok in tokens if not is_boundary_token(tok)),
            "tokens": tokens,
            "slices": slices,
            "etymon_id": etymon,
            "blind_cog_id": blind_cog,
            "badges": sorted(set(badges)),
        }
        raw_svi = pf.get("stressed_vowel_index")
        svi: int | None = None
        if raw_svi is not None:
            try:
                parsed_svi = int(raw_svi)
                if parsed_svi >= 0:
                    svi = parsed_svi
            except (TypeError, ValueError):
                svi = None

        svis: list[int] = []
        raw_svis = pf.get("stressed_vowel_indices")
        if isinstance(raw_svis, (list, tuple)):
            for item in raw_svis:
                try:
                    iv = int(item)
                except (TypeError, ValueError):
                    continue
                if iv >= 0 and iv not in svis:
                    svis.append(iv)
        if svi is None and svis:
            svi = svis[0]

        if svi is not None:
            proto_entry["stressed_vowel_index"] = svi
            if len(svis) >= 2:
                proto_entry["stressed_vowel_indices"] = svis
            st_tok_idx = _resolve_stressed_token_index(tokens, svi)
            sec_tok_indices: list[int] = []
            if len(svis) >= 2:
                for sec_v in svis:
                    if sec_v == svi:
                        continue
                    sec_ti = _resolve_stressed_token_index(tokens, sec_v)
                    if sec_ti is not None and sec_ti != st_tok_idx and sec_ti not in sec_tok_indices:
                        sec_tok_indices.append(sec_ti)
            if st_tok_idx is not None:
                proto_entry["stressed_token_index"] = st_tok_idx
                if sec_tok_indices:
                    proto_entry["secondary_stressed_token_indices"] = sec_tok_indices
                proto_entry["stress_marked_form"] = _format_stress_marked_surface(
                    tokens,
                    st_tok_idx,
                    secondary_token_indices=sec_tok_indices,
                )
        forms_by_concept[cid][nid].append(proto_entry)

        for vr in pf.get("validity_by_view") or []:
            reg = str(vr["regime"])
            vw = str(vr["view"])
            alts = [" ".join(str(tok) for tok in alt) for alt in (vr.get("tie_alternatives") or [])]
            if alts:
                tie_alts_by_key[(nid, cid, reg, vw)] = alts

    # Index CLDF cognates by Form_ID
    cognates_by_form: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in cognates_rows:
        cognates_by_form[str(row["Form_ID"])].append(row)

    # Extract CLDF leaf forms
    loan_event_by_id: dict[str, dict[str, Any]] = {
        str(ln["event_id"]): ln for ln in loans_list if ln.get("event_id")
    }
    total_leaf_forms = 0
    loan_leaf_forms = 0
    leaves_with_stress_marks: set[str] = set()
    for row in forms_rows:
        cid = str(row["Parameter_ID"])
        if cid not in known_concepts:
            continue
        blind_lid = str(row["Language_ID"])
        nid = blind_leaf_id_map.get(blind_lid, blind_lid)
        blind_fid = str(row["ID"])
        fl_row = forms_loans_by_blind_fid.get(blind_fid) or {}
        truth_fid = str(fl_row.get("Raw_Form_ID") or "").strip() or blind_to_raw_form.get(blind_fid, blind_fid)
        tokens = [tok for tok in str(row.get("Segments", "")).split() if tok]
        surface = str(row.get("Form") or "".join(t for t in tokens if not is_boundary_token(t)))

        cog_rows = cognates_by_form.get(blind_fid, [])
        slices: list[dict[str, Any]] = []
        for crow in cog_rows:
            start, end = _parse_segment_slice(crow.get("Segment_Slice", ""), len(tokens))
            bcog = str(crow.get("Cognateset_ID", ""))
            raw_ety = str(crow.get("Raw_Etymon_ID") or "").strip() or blind_to_raw_cog.get(bcog, bcog)
            doubt = str(crow.get("Doubt", "false")).strip().lower() == "true"
            slices.append(
                {
                    "start": start,
                    "end": end,
                    "role": "root",
                    "etymon": raw_ety,
                    "blind_cog": bcog,
                    "doubt": doubt,
                }
            )
        slices.sort(key=lambda s: (s["start"], s["end"]))
        _infer_leaf_slice_roles(
            tokens,
            slices,
            truth_slice_roles=leaf_truth_slice_roles.get((nid, cid)),
        )

        primary_ety = next((s["etymon"] for s in slices if s["role"] == "root"), slices[0]["etymon"] if slices else "")
        primary_bcog = next(
            (s["blind_cog"] for s in slices if s["role"] == "root"),
            slices[0]["blind_cog"] if slices else "",
        )

        badges = set(form_badges_by_truth_id.get(truth_fid, set()))
        badges |= node_concept_badges.get((nid, cid), set())
        fl_is_loan = str(fl_row.get("Loan", "false")).strip().lower() == "true"
        if str(row.get("Loan", "false")).strip().lower() == "true" or fl_is_loan or "LOAN" in primary_ety:
            badges.add("LOAN")
        if any(sl["role"] == "compound_stem" for sl in slices) or "+" in tokens:
            badges.add("COMPOUND")
            concept_meta[cid]["has_compound"] = True

        total_leaf_forms += 1
        if "LOAN" in badges:
            loan_leaf_forms += 1
            concept_meta[cid]["has_loan"] = True

        loan_meta = dict(form_loan_meta_by_truth_id.get(truth_fid) or {})
        fl_loan_eid = str(fl_row.get("Loan_Event_ID") or "").strip()
        if fl_loan_eid:
            loan_meta.setdefault("loan_event_id", fl_loan_eid)
            ln_ev = loan_event_by_id.get(fl_loan_eid)
            if ln_ev:
                if ln_ev.get("donor_node_id") and not loan_meta.get("loan_donor_node_id"):
                    loan_meta["loan_donor_node_id"] = ln_ev["donor_node_id"]
                ln_prov = _extract_loan_provenance(ln_ev.get("details") or {})
                if ln_prov["wanderwort_chain_id"] or ln_prov["wanderwort_hop"] > 0 or ln_prov["imported_marginal_segments"] or ln_prov["phonotactic_repairs"] > 0:
                    loan_meta.setdefault("wanderwort_chain_id", ln_prov["wanderwort_chain_id"])
                    loan_meta.setdefault("wanderwort_hop", ln_prov["wanderwort_hop"])
                    loan_meta.setdefault("phonotactic_repairs", ln_prov["phonotactic_repairs"])
                    loan_meta.setdefault("repair_strategy", ln_prov["repair_strategy"])
                    loan_meta.setdefault("imported_marginal_segments", ln_prov["imported_marginal_segments"])

        form_entry: dict[str, Any] = {
            "form_id": blind_fid,
            "truth_form_id": truth_fid,
            "node_id": nid,
            "is_leaf": True,
            "form": surface,
            "tokens": tokens,
            "slices": slices,
            "etymon_id": primary_ety,
            "blind_cog_id": primary_bcog,
            "badges": sorted(badges),
        }
        if blind_leaf_id_map:
            form_entry["blind_node_id"] = blind_lid
        leaf_st_idx = _find_marked_stress_token_index(tokens)
        if leaf_st_idx is not None:
            form_entry["stressed_token_index"] = leaf_st_idx
            form_entry["has_stress_mark"] = True
            leaves_with_stress_marks.add(nid)
        elif "ˈ" in surface:
            form_entry["has_stress_mark"] = True
            leaves_with_stress_marks.add(nid)
        if loan_meta:
            form_entry.update(loan_meta)
        forms_by_concept[cid][nid].append(form_entry)

    # Blind-only fallback: if proto_lexicons lacked leaf_stress_transcribed but any leaf carried ˈ, annotate leaves
    if not leaf_stress_transcribed and leaves_with_stress_marks:
        for node in tree["nodes"]:
            if node.get("is_leaf") and "stress_transcribed" not in node:
                node["stress_transcribed"] = node["id"] in leaves_with_stress_marks

    # Track citation cell IDs per (node_id, concept_id) and known cells per concept
    citation_cell_by_node_concept: dict[tuple[str, str], str] = {}
    known_cells_by_concept: dict[str, list[str]] = defaultdict(list)
    for cid, pdata in paradigms_by_concept.items():
        for cell_id in pdata.get("cells_order") or ():
            if cell_id not in known_cells_by_concept[cid]:
                known_cells_by_concept[cid].append(cell_id)
        for nid, ndata in (pdata.get("by_node") or {}).items():
            cc = str(ndata.get("citation_cell_id") or "").strip()
            if cc:
                citation_cell_by_node_concept[(nid, cid)] = cc

    # Derivation steps per concept (collapsed across slots & paradigm cells within same event/tag)
    # Build lookup from form_id -> concept_id using all known citation forms + regex
    form_to_concept: dict[str, str] = {}
    citation_form_ids: set[str] = set()
    for pf in proto_lexicons.get("proto_forms") or []:
        cid = str(pf.get("concept_id") or "")
        nid = str(pf.get("node_id") or "")
        cc = str(pf.get("cell_id") or "").strip()
        if cid in known_concepts and nid and cc:
            citation_cell_by_node_concept.setdefault((nid, cid), cc)
            if cc not in known_cells_by_concept[cid]:
                known_cells_by_concept[cid].append(cc)

    for cid, by_node in forms_by_concept.items():
        for nid, flist in by_node.items():
            for f in flist:
                form_to_concept[f["form_id"]] = cid
                form_to_concept[f["truth_form_id"]] = cid
                citation_form_ids.add(f["form_id"])
                citation_form_ids.add(f["truth_form_id"])
                if (nid, cid) not in citation_cell_by_node_concept:
                    inferred_cell = _extract_cell_id_from_form_id(
                        f["truth_form_id"], known_cells_by_concept.get(cid, ())
                    )
                    if inferred_cell:
                        citation_cell_by_node_concept[(nid, cid)] = inferred_cell

    default_citation_cell_by_concept: dict[str, str | None] = {}
    for cid in concept_order:
        counts: dict[str, int] = defaultdict(int)
        for (_, c_key), cc in citation_cell_by_node_concept.items():
            if c_key == cid and cc:
                counts[cc] += 1
        if counts:
            default_citation_cell_by_concept[cid] = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            default_citation_cell_by_concept[cid] = None

    _MILESTONE_KEEP_TAGS = frozenset(
        {
            "ANALOGY",
            "CITATION_SHIFT",
            "CELL_GAIN",
            "CELL_LOSS",
            "CLASS_SPLIT",
            "LOAN",
            "SEM_SHIFT",
            "NOISE",
            "COMPOUND",
            "TONOGENESIS",
            "TONE_DRIFT",
            "TONE_LOSS",
            "PROSODY_SHIFT",
        }
    )

    event_time_sorted = sorted(
        event_time_by_id.items(),
        key=lambda kv: (-len(kv[0]), kv[0]),
    )
    donated_to_compounds: dict[str, set[str]] = defaultdict(set)
    grouped_steps: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for edge in traces_file.get("edges") or []:
        tag = str(edge["tag"])
        if tag == "COPY":
            continue
        src_fid = str(edge["source_form_id"])
        dst_fid = str(edge["target_form_id"])

        # Target-first concept ownership resolution: NEVER fall back to src_cid before parsing dst_fid!
        dst_cid = form_to_concept.get(dst_fid) or _extract_concept_id_from_form_id(dst_fid, known_concepts)
        src_cid = form_to_concept.get(src_fid) or _extract_concept_id_from_form_id(src_fid, known_concepts)

        if tag == "COMPOUND":
            if dst_cid is not None:
                if src_cid is not None and dst_cid != src_cid:
                    # Donor stem contributed to another concept's compound: attach ONLY to dst_cid
                    donated_to_compounds[src_cid].add(dst_cid)
                cid = dst_cid
            else:
                dst_raw_tok = _extract_any_concept_token(dst_fid)
                if dst_raw_tok is not None and dst_raw_tok != src_cid:
                    # Compound targets a non-core / latent-pool concept; do not leak into src_cid
                    continue
                cid = src_cid
        else:
            cid = dst_cid or src_cid

        if cid is None or cid not in known_concepts:
            continue

        bid = str(edge["branch_id"])
        eid = str(edge["event_id"])
        note = edge.get("note")
        parent_nid = bid.split("->", 1)[0] if "->" in bid else ""
        recipient = bid.split("->", 1)[1] if "->" in bid else bid

        known_cells = known_cells_by_concept.get(cid, ())
        cit_cell_dst = citation_cell_by_node_concept.get((recipient, cid)) or default_citation_cell_by_concept.get(cid)
        cit_cell_src = (
            citation_cell_by_node_concept.get((parent_nid, cid))
            or cit_cell_dst
            or default_citation_cell_by_concept.get(cid)
        )

        is_cit_dst = _is_citation_form_id(dst_fid, citation_form_ids, cit_cell_dst, known_cells)
        is_cit_src = _is_citation_form_id(src_fid, citation_form_ids, cit_cell_src, known_cells)
        edge_affects_citation = bool(is_cit_dst or is_cit_src)
        cell_dst = _extract_cell_id_from_form_id(dst_fid, known_cells)
        cell_src = _extract_cell_id_from_form_id(src_fid, known_cells)
        edge_cell = cell_dst or cell_src

        # Look up time/step_order/event_kind from event_id (note: golden fixture appends _<form_id> to event_id)
        ev_info = event_time_by_id.get(eid)
        matched_eid = eid
        if ev_info is None:
            # Match longest candidate event_id on an underscore boundary to avoid EVT_1/EVT_10 collisions
            for cand_eid, info in event_time_sorted:
                if eid.startswith(cand_eid + "_"):
                    ev_info = info
                    matched_eid = cand_eid
                    break
        time_ky, step_order, rule_id, event_kind = ev_info if ev_info else (0.0, 0, None, "")
        if time_ky == 0.0 and bid in branch_by_id:
            time_ky = round(0.5 * (branch_by_id[bid]["t_start_ky"] + branch_by_id[bid]["t_end_ky"]), 4)

        # Promote v0.2 tonal edges and v0.4 paradigm-evolution edges to dedicated tags
        ev_det_edge = event_details_by_id.get(matched_eid) or event_details_by_id.get(eid) or {}
        ev_op_edge = str(ev_det_edge.get("operation") or ev_det_edge.get("kind") or "").strip().lower()
        note_str = str(note or "").strip()
        if event_kind == "tone_drift" and tag == "SUB":
            tag = "TONE_DRIFT"
        elif event_kind == "tone_loss" and tag == "DEL":
            tag = "TONE_LOSS"
        elif tag == "AFFIX" and (
            ev_op_edge == "paradigm_feature_gain" or note_str.startswith("paradigm_feature_gain:")
        ):
            tag = "CELL_GAIN"
            edge_affects_citation = False
        elif tag == "ANALOGY" and (
            ev_op_edge == "paradigm_class_split" or note_str.startswith("paradigm_class_split:")
        ):
            tag = "CLASS_SPLIT"
            edge_affects_citation = bool(is_cit_dst)

        # Update paradigm/concept badges from exact derivation tags too
        if tag in ("ANALOGY", "CITATION_SHIFT", "CELL_GAIN", "CELL_LOSS", "CLASS_SPLIT"):
            if cid in paradigms_by_concept and recipient in paradigms_by_concept[cid]["by_node"]:
                cur_b = set(paradigms_by_concept[cid]["by_node"][recipient]["badges"])
                cur_b.add(tag)
                paradigms_by_concept[cid]["by_node"][recipient]["badges"] = sorted(cur_b)
        if ev_op_edge == "paradigm_feature_loss" or note_str.startswith("paradigm_feature_loss:"):
            if cid in paradigms_by_concept and recipient in paradigms_by_concept[cid]["by_node"]:
                cur_b = set(paradigms_by_concept[cid]["by_node"][recipient]["badges"])
                cur_b.add("CELL_LOSS")
                paradigms_by_concept[cid]["by_node"][recipient]["badges"] = sorted(cur_b)
        if tag in ("LOAN", "NOISE", "SEM_SHIFT", "COMPOUND", "FUSION", "ANALOGY", "CITATION_SHIFT", "CELL_GAIN", "CELL_LOSS", "CLASS_SPLIT"):
            for f in forms_by_concept[cid].get(recipient, ()):
                if f["truth_form_id"] == dst_fid or f["form_id"] == dst_fid:
                    if tag not in f["badges"]:
                        f["badges"] = sorted(set(f["badges"]) | {tag})

        # Collapse multi-cell paradigm events sharing (cid, bid, eid, tag) into ONE step
        gkey = (cid, bid, eid, tag)
        slot_inc = max(1, len(edge.get("source_slot_ids") or []), len(edge.get("target_slot_ids") or []))
        existing = grouped_steps.get(gkey)
        if existing is None:
            grouped_steps[gkey] = {
                "concept_id": cid,
                "branch_id": bid,
                "event_id": eid,
                "base_event_id": matched_eid,
                "time_ky": time_ky,
                "step_order": step_order,
                "tag": tag,
                "src_form": src_fid,
                "dst_form": dst_fid,
                "notes": [str(note)] if note else [],
                "n_slots": slot_inc,
                "rule_id": rule_id,
                "rule_dsl": rule_dsl_by_id.get(rule_id) if rule_id else None,
                "affected_cells": [edge_cell] if edge_cell else [],
                "affects_citation": edge_affects_citation,
                "_has_cit_pair": edge_affects_citation,
            }
        else:
            existing["n_slots"] += slot_inc
            if edge_cell and edge_cell not in existing["affected_cells"]:
                existing["affected_cells"].append(edge_cell)
            if edge_affects_citation:
                existing["affects_citation"] = True
                if not existing["_has_cit_pair"]:
                    existing["src_form"] = src_fid
                    existing["dst_form"] = dst_fid
                    existing["_has_cit_pair"] = True
            if note and str(note) not in existing["notes"] and len(existing["notes"]) < 6:
                existing["notes"].append(str(note))

    # Attach quiet donated_to_compounds metadata to donor concepts
    for src_cid, targets in donated_to_compounds.items():
        if src_cid in concept_meta and targets:
            concept_meta[src_cid]["donated_to_compounds"] = sorted(targets)

    derivation_steps_by_concept: dict[str, list[dict[str, Any]]] = {cid: [] for cid in concept_order}
    covered_event_keys: set[tuple[str, str, str]] = set()
    covered_event_tag_keys: set[tuple[str, str, str, str]] = set()
    for rec in grouped_steps.values():
        cid = rec.pop("concept_id")
        raw_notes = rec.pop("notes")
        base_eid = rec.pop("base_event_id")
        rule_id = rec.pop("rule_id", None)
        rec.pop("_has_cit_pair", None)
        tag = rec["tag"]

        # Keep citation-affecting steps + paradigm/lexical milestone tags
        if not rec["affects_citation"] and tag not in _MILESTONE_KEEP_TAGS:
            continue

        raw_note = "; ".join(raw_notes) if raw_notes else None
        summary_str, affix_val, resolved_dsl = _summarize_derivation_step(tag, raw_notes, rec["rule_dsl"])
        ev_details = event_details_by_id.get(base_eid) or event_details_by_id.get(rec["event_id"]) or {}
        rule_rec = rule_by_id.get(rule_id) if rule_id else None

        if rule_rec:
            if rule_rec.get("areal_source_branch_id"):
                rec["areal_source_branch_id"] = rule_rec["areal_source_branch_id"]
            if rule_rec.get("areal_source_rule_id"):
                rec["areal_source_rule_id"] = rule_rec["areal_source_rule_id"]
            if rule_rec.get("linkage_group_id"):
                rec["linkage_group_id"] = rule_rec["linkage_group_id"]
            if rule_rec.get("linkage_origin_branch_id"):
                rec["linkage_origin_branch_id"] = rule_rec["linkage_origin_branch_id"]

        if tag == "LOAN":
            loan_prov = _extract_loan_provenance(ev_details)
            extra_notes = [n for n in loan_prov["notes"] if n not in summary_str]
            if extra_notes:
                summary_str = f"{summary_str} [{'; '.join(extra_notes)}]"
            if loan_prov["wanderwort_chain_id"]:
                rec["wanderwort_chain_id"] = loan_prov["wanderwort_chain_id"]
            if loan_prov["wanderwort_hop"] > 0:
                rec["wanderwort_hop"] = loan_prov["wanderwort_hop"]
            if loan_prov["phonotactic_repairs"] > 0:
                rec["phonotactic_repairs"] = loan_prov["phonotactic_repairs"]
                rec["repair_strategy"] = loan_prov["repair_strategy"]
            if loan_prov["imported_marginal_segments"]:
                rec["imported_marginal_segments"] = loan_prov["imported_marginal_segments"]
        elif tag == "AFFIX" and ev_details.get("grammaticalized"):
            src_form = str(ev_details.get("grammaticalized_source_form") or "").strip()
            src_ety = str(ev_details.get("grammaticalized_from_etymon_id") or "").strip()
            src_cid = str(ev_details.get("grammaticalized_from_concept_id") or "").strip()
            gram_ref = f"*{src_form}" if src_form else src_ety
            if gram_ref:
                rec["grammaticalized_from"] = gram_ref
                if src_form and f"*{src_form}" not in summary_str:
                    if "grammaticalized <" in summary_str:
                        summary_str = re.sub(r"grammaticalized < [^)]+", f"grammaticalized < *{src_form}", summary_str)
                    else:
                        summary_str = f"{summary_str} (grammaticalized < *{src_form})"
            if src_cid:
                rec["grammaticalized_from_concept_id"] = src_cid
        elif tag == "SEM_SHIFT" and ev_details.get("mechanism") == "core_colex_shift":
            src_cid = str(ev_details.get("source_core_concept_id") or "").strip()
            if src_cid and "colexified/derived" not in summary_str:
                summary_str = f"colexified/derived ← {src_cid}"
        elif tag in ("CELL_GAIN", "CELL_LOSS", "CLASS_SPLIT"):
            ev_op = str(ev_details.get("operation") or "").strip().lower()
            if ev_op in ("paradigm_feature_gain", "paradigm_feature_loss", "paradigm_class_split"):
                summary_str = _format_paradigm_evolution_summary(ev_op, ev_details)
                rec["operation"] = ev_op
            for copy_k in (
                "cells_before",
                "cells_after",
                "added_cells",
                "removed_cells",
                "new_class_id",
                "condition",
                "homophonous_triggered",
                "grammaticalized",
                "grammaticalized_source_form",
                "grammaticalized_from_etymon_id",
                "grammaticalized_from_concept_id",
                "citation_shifts_count",
                "e_score",
                "i_score",
            ):
                if ev_details.get(copy_k) is not None:
                    rec[copy_k] = ev_details[copy_k]
            if tag == "CELL_GAIN" and ev_details.get("grammaticalized"):
                src_form = str(ev_details.get("grammaticalized_source_form") or "").strip()
                src_ety = str(ev_details.get("grammaticalized_from_etymon_id") or "").strip()
                gram_ref = f"*{src_form}" if src_form else src_ety
                if gram_ref:
                    rec["grammaticalized_from"] = gram_ref
        elif tag == "ANALOGY":
            mult = _extract_cell_pressure_multiplier(ev_details)
            if mult is not None:
                rec["cell_pressure_multiplier"] = mult

        rec["rule_dsl"] = resolved_dsl
        rec["summary"] = summary_str
        rec["raw_note"] = raw_note
        rec["note"] = summary_str
        if affix_val:
            rec["affix"] = affix_val

        # Order affected_cells consistently with paradigm cells_order when available
        c_order = known_cells_by_concept.get(cid, ())
        if c_order and rec["affected_cells"]:
            rank = {c: i for i, c in enumerate(c_order)}
            rec["affected_cells"].sort(key=lambda c: (rank.get(c, 999), c))

        derivation_steps_by_concept[cid].append(rec)
        covered_event_keys.add((cid, rec["branch_id"], rec["event_id"]))
        covered_event_keys.add((cid, rec["branch_id"], base_eid))
        covered_event_tag_keys.add((cid, rec["branch_id"], rec["event_id"], tag))
        covered_event_tag_keys.add((cid, rec["branch_id"], base_eid, tag))

    # Synthesize missing event-level steps (tonogenesis, tone_drift, tone_loss, prosody_shift, sound_change,
    # and v0.4 paradigm_feature_gain / paradigm_feature_loss / paradigm_class_split) from events.json
    _SYNTH_KIND_TO_TAG = {
        "tonogenesis": "TONOGENESIS",
        "tone_drift": "TONE_DRIFT",
        "tone_loss": "TONE_LOSS",
        "prosody_shift": "PROSODY_SHIFT",
        "sound_change": "SOUND_CHANGE",
    }
    _MORPH_OP_TO_TAG = {
        "paradigm_feature_gain": "CELL_GAIN",
        "paradigm_feature_loss": "CELL_LOSS",
        "paradigm_class_split": "CLASS_SPLIT",
    }
    for ev in events_file.get("events") or []:
        kind_lower = str(ev.get("event_kind") or "").lower()
        details = dict(ev.get("details") or {})
        op_lower = str(details.get("operation") or details.get("kind") or "").strip().lower()
        is_pfe_morph = kind_lower == "morphology" and op_lower in _MORPH_OP_TO_TAG
        if kind_lower not in _SYNTH_KIND_TO_TAG and not is_pfe_morph:
            continue
        eid = str(ev["event_id"])
        bid = str(ev["branch_id"])
        time_ky = _round_opt(ev.get("time_from_root_ky"), 4) or 0.0
        if time_ky == 0.0 and bid in branch_by_id:
            time_ky = round(0.5 * (branch_by_id[bid]["t_start_ky"] + branch_by_id[bid]["t_end_ky"]), 4)
        step_order = int(ev.get("step_order", 0))
        rid = str(ev["rule_id"]) if ev.get("rule_id") else None
        rule_dsl = rule_dsl_by_id.get(rid) if rid else None
        recipient = bid.split("->", 1)[1] if "->" in bid else bid

        raw_concepts = [str(c) for c in (ev.get("affected_concept_ids") or [])]
        raw_forms = [str(f) for f in (ev.get("affected_form_ids") or [])]

        forms_by_cid: dict[str, list[str]] = defaultdict(list)
        for fid in raw_forms:
            fcid = form_to_concept.get(fid) or _extract_concept_id_from_form_id(fid, known_concepts)
            if fcid and fcid in known_concepts:
                forms_by_cid[fcid].append(fid)

        target_cids: list[str] = []
        seen_cids: set[str] = set()
        for c in raw_concepts:
            if c in known_concepts and c not in seen_cids:
                seen_cids.add(c)
                target_cids.append(c)
        for c in forms_by_cid:
            if c not in seen_cids:
                seen_cids.add(c)
                target_cids.append(c)

        synth_tag = _MORPH_OP_TO_TAG[op_lower] if is_pfe_morph else _SYNTH_KIND_TO_TAG[kind_lower]
        tr_map = tone_realizations.get(recipient) or {}

        for cid in target_cids:
            if is_pfe_morph:
                if (cid, bid, eid, synth_tag) in covered_event_tag_keys:
                    continue
            elif (cid, bid, eid) in covered_event_keys:
                continue
            cid_forms = forms_by_cid.get(cid, [])
            known_cells = known_cells_by_concept.get(cid, ())
            cit_cell = (
                citation_cell_by_node_concept.get((recipient, cid))
                or default_citation_cell_by_concept.get(cid)
            )
            cit_forms = [
                fid for fid in cid_forms if _is_citation_form_id(fid, citation_form_ids, cit_cell, known_cells)
            ]

            # For sound_change, only synthesize if a citation form was affected (or no form IDs were logged)
            if kind_lower == "sound_change" and cid_forms and not cit_forms:
                continue
            # For tonal/prosodic events, skip if specific forms were logged for cid and none touch citation
            if kind_lower in ("tonogenesis", "tone_drift", "tone_loss", "prosody_shift") and cid_forms and not cit_forms:
                continue

            affected_cells: list[str] = []
            if is_pfe_morph:
                if op_lower == "paradigm_feature_gain":
                    affected_cells = _parse_cell_id_list(details.get("added_cells"))
                elif op_lower == "paradigm_feature_loss":
                    affected_cells = _parse_cell_id_list(details.get("removed_cells"))
            for fid in cid_forms:
                ec = _extract_cell_id_from_form_id(fid, known_cells)
                if ec and ec not in affected_cells:
                    affected_cells.append(ec)
            if known_cells and affected_cells:
                rank = {c: i for i, c in enumerate(known_cells)}
                affected_cells.sort(key=lambda c: (rank.get(c, 999), c))

            # Build clean linguistic summary
            if is_pfe_morph:
                summary_str = _format_paradigm_evolution_summary(op_lower, details)
            elif synth_tag == "TONOGENESIS":
                mech = str(details.get("mechanism") or details.get("trigger") or "").lower()
                reg_str = (
                    ", ".join(f"{k} {v}" for k, v in list(tr_map.items())[:4])
                    if tr_map
                    else ""
                )
                if "onset" in mech or "registr" in mech or (rule_dsl and "VOICED" in rule_dsl.upper()):
                    lead = "Onset-conditioned registrogenesis"
                elif "coda" in mech or "laryngeal" in mech:
                    lead = "Coda-conditioned tonogenesis"
                else:
                    lead = "Tonogenesis"
                summary_str = (
                    f"{lead} — acquires contrastive tones ({reg_str})"
                    if reg_str
                    else f"{lead} — syllables acquire contrastive tones"
                )
            elif synth_tag == "TONE_DRIFT":
                mech = str(details.get("mechanism") or details.get("operation") or "").replace("_", " ").strip()
                reg_str = (
                    ", ".join(f"{k} {v}" for k, v in list(tr_map.items())[:4])
                    if tr_map
                    else ""
                )
                if mech and reg_str:
                    summary_str = f"Tonal drift ({mech}) — system: {reg_str}"
                elif mech:
                    summary_str = f"Tonal drift ({mech})"
                elif reg_str:
                    summary_str = f"Tonal drift — contour shift ({reg_str})"
                else:
                    summary_str = "Tonal drift / contour shift"
            elif synth_tag == "TONE_LOSS":
                mech = str(details.get("mechanism") or details.get("reason") or "").replace("_", " ").strip()
                summary_str = (
                    f"Tone loss / tonoexodus ({mech})"
                    if mech
                    else "Tone loss (tonoexodus) — contrastive tones neutralize"
                )
            elif synth_tag == "PROSODY_SHIFT":
                summary_str = _format_prosody_shift_summary(details)
            else:
                summary_str = f"Sound change: {rule_dsl}" if rule_dsl else "Sound change"

            primary_fid = (cit_forms[0] if cit_forms else (cid_forms[0] if cid_forms else ""))
            raw_detail_str = (
                f"{kind_lower}:" + ",".join(f"{k}={v}" for k, v in details.items() if v is not None)
                if details
                else kind_lower
            )
            synth_step: dict[str, Any] = {
                "branch_id": bid,
                "event_id": eid,
                "time_ky": time_ky,
                "step_order": step_order,
                "tag": synth_tag,
                "src_form": primary_fid,
                "dst_form": primary_fid,
                "n_slots": 1,
                "rule_dsl": rule_dsl,
                "summary": summary_str,
                "raw_note": raw_detail_str,
                "note": summary_str,
                "affected_cells": affected_cells,
                "affects_citation": False if is_pfe_morph else True,
                "synthesized": True,
            }
            if is_pfe_morph:
                synth_step["operation"] = op_lower
                for copy_k in (
                    "cells_before",
                    "cells_after",
                    "added_cells",
                    "removed_cells",
                    "new_class_id",
                    "condition",
                    "homophonous_triggered",
                    "grammaticalized",
                    "grammaticalized_source_form",
                    "grammaticalized_from_etymon_id",
                    "grammaticalized_from_concept_id",
                    "citation_shifts_count",
                    "e_score",
                    "i_score",
                ):
                    if details.get(copy_k) is not None:
                        synth_step[copy_k] = details[copy_k]
                if synth_tag == "CELL_GAIN" and details.get("grammaticalized"):
                    src_form = str(details.get("grammaticalized_source_form") or "").strip()
                    src_ety = str(details.get("grammaticalized_from_etymon_id") or "").strip()
                    gram_ref = f"*{src_form}" if src_form else src_ety
                    if gram_ref:
                        synth_step["grammaticalized_from"] = gram_ref
            if rid and rid in rule_by_id:
                rrec = rule_by_id[rid]
                if rrec.get("areal_source_branch_id"):
                    synth_step["areal_source_branch_id"] = rrec["areal_source_branch_id"]
                if rrec.get("areal_source_rule_id"):
                    synth_step["areal_source_rule_id"] = rrec["areal_source_rule_id"]
                if rrec.get("linkage_group_id"):
                    synth_step["linkage_group_id"] = rrec["linkage_group_id"]
                if rrec.get("linkage_origin_branch_id"):
                    synth_step["linkage_origin_branch_id"] = rrec["linkage_origin_branch_id"]
            derivation_steps_by_concept[cid].append(synth_step)
            covered_event_keys.add((cid, bid, eid))
            covered_event_tag_keys.add((cid, bid, eid, synth_tag))

    for cid in derivation_steps_by_concept:
        derivation_steps_by_concept[cid].sort(
            key=lambda s: (s["time_ky"], s["step_order"], s["branch_id"], s["tag"], s["dst_form"])
        )
        _attach_branch_form_previews(
            derivation_steps_by_concept[cid],
            forms_by_concept[cid],
            branch_by_id,
        )

    # Identifiability Oracle (compacted)
    oracle_regimes: list[str] = []
    oracle_views: list[str] = []
    oracle_summaries: list[dict[str, Any]] = []
    for s in oracle_file.get("summaries") or []:
        reg = str(s["regime"])
        vw = str(s["view"])
        if reg not in oracle_regimes:
            oracle_regimes.append(reg)
        if vw not in oracle_views:
            oracle_views.append(vw)
        oracle_summaries.append(
            {
                "regime": reg,
                "view": vw,
                "subset": str(s["subset"]),
                "n": int(s["num_evaluated"]),
                "l0": _round_opt(s.get("level_0_etymon_identifiable_rate"), 4),
                "l1_ex": _round_opt(s.get("level_i_exact_identifiable_rate"), 4),
                "l1_rel": _round_opt(s.get("level_i_up_to_relabel_rate"), 4),
                "l1_tub": _round_opt(s.get("level_i_consistent_tie_upper_bound"), 4),
                "l1_bte": _round_opt(s.get("level_i_bayes_tie_expectation"), 4),
                "l2_s_ex": _round_opt(s.get("level_ii_sankoff_exact_rate"), 4),
                "l2_s_ned": _round_opt(s.get("level_ii_sankoff_mean_ned"), 4),
                "l2_l_ex": _round_opt(s.get("level_ii_loo_ctmc_exact_rate"), 4),
                "l2_l_ned": _round_opt(s.get("level_ii_loo_ctmc_mean_ned"), 4),
                "hoen": _round_opt(s.get("level_ii_hoenigswald_mean"), 4),
                "nat": _round_opt(s.get("level_ii_directional_naturalness_mean"), 4),
                "bcubed": _round_opt(s.get("level_ii_bcubed_f1"), 4),
                "p_gain": _round_opt(s.get("paradigm_gain_exact_rate"), 4),
                "fmc": {str(k): int(v) for k, v in (s.get("failure_mode_counts") or {}).items() if int(v) > 0},
                "cal_p": _round_opt(s.get("binomial_tie_calibration_pvalue"), 4),
            }
        )

    oracle_records: dict[str, dict[str, Any]] = {}
    validated_count = 0
    underdetermined_count = 0
    primary_rv_counted = 0

    for rec in oracle_file.get("records") or []:
        nid = str(rec["node_id"])
        cid = str(rec["concept_id"])
        if cid not in known_concepts:
            continue
        l0 = rec.get("level_0") or {}
        l1_map = {(str(x["regime"]), str(x["view"])): x for x in (rec.get("level_i_by_view") or [])}
        l2_map = {(str(x["regime"]), str(x["view"])): x for x in (rec.get("level_ii_by_view") or [])}

        by_rv: dict[str, dict[str, Any]] = {}
        for rv_key in sorted(set(l1_map) | set(l2_map)):
            reg, vw = rv_key
            l1 = l1_map.get(rv_key)
            l2 = l2_map.get(rv_key)
            cell: dict[str, Any] = {}
            if l1 is not None:
                val = str(l1["recommended_validity"])
                cell["v"] = val
                cell["fs"] = int(l1["exact_fiber_size"])
                cell["tub"] = _round_opt(l1.get("consistent_tie_upper_bound"), 4)
                cell["bte"] = _round_opt(l1.get("bayes_tie_expectation"), 4)
                cell["fm"] = [str(m) for m in (l1.get("dominant_failure_modes") or [])]
                if l1.get("validity_note"):
                    cell["note"] = str(l1["validity_note"])
                ta = tie_alts_by_key.get((nid, cid, reg, vw))
                if ta:
                    cell["ta"] = ta
                slots_compact = []
                for sr in l1.get("slot_results") or []:
                    cands = [str(c) for c in (sr.get("fiber_candidates") or [])][:_MAX_SLOT_CANDIDATES_DISPLAY]
                    slots_compact.append(
                        [
                            int(sr["slot_index"]),
                            str(sr["true_token"]),
                            int(sr["fiber_size"]),
                            str(sr["failure_mode"]),
                            cands,
                        ]
                    )
                cell["slots"] = slots_compact

                if reg == "blind_observed__with_outgroups" and vw == "raw_tokens":
                    primary_rv_counted += 1
                    if val == "validated_target":
                        validated_count += 1
                    elif val == "underdetermined":
                        underdetermined_count += 1

            if l2 is not None:
                cell["s_ex"] = bool(l2["sankoff_exact_match"])
                cell["s_ned"] = _round_opt(l2.get("sankoff_ned"), 4)
                cell["s_tok"] = " ".join(str(t) for t in (l2.get("sankoff_predicted_tokens") or []))
                cell["l_ex"] = bool(l2["loo_ctmc_exact_match"])
                cell["l_ned"] = _round_opt(l2.get("loo_ctmc_ned"), 4)
                cell["l_post"] = _round_opt(l2.get("loo_ctmc_posterior_of_truth"), 4)
                cell["l_tok"] = " ".join(str(t) for t in (l2.get("loo_ctmc_map_tokens") or []))
                cell["hoen"] = _round_opt(l2.get("hoenigswald_split_free_score"), 4)
                cell["nat"] = _round_opt(l2.get("directional_naturalness_score"), 4)
                cell["bcubed"] = _round_opt(l2.get("bcubed_f1"), 4)

            by_rv[f"{reg}|{vw}"] = cell

        pcomp_raw = rec.get("paradigm_comparison")
        pcomp = None
        if pcomp_raw is not None:
            pcomp = {
                "cit_fs": int(pcomp_raw["citation_only_fiber_size"]),
                "par_fs": int(pcomp_raw["with_paradigms_fiber_size"]),
                "cit_post": _round_opt(pcomp_raw.get("citation_only_loo_ctmc_posterior"), 4),
                "par_post": _round_opt(pcomp_raw.get("with_paradigms_loo_ctmc_posterior"), 4),
                "resolves": bool(pcomp_raw["paradigm_resolves_ambiguity"]),
            }

        oracle_records[f"{nid}|{cid}"] = {
            "node_id": nid,
            "concept_id": cid,
            "l0": {
                "id": bool(l0.get("etymon_identifiable", False)),
                "comp": int(l0.get("num_competing_etymons", 0)),
                "tie_p": _round_opt(l0.get("etymon_tie_probability"), 4),
                "hom": bool(l0.get("parallel_semantic_shift_homoplasy", False)),
                "full": bool(l0.get("fully_cognate_across_children", False)),
                "frac": _round_opt(l0.get("cognate_leaf_fraction"), 4),
            },
            "pcomp": pcomp,
            "rv": by_rv,
        }

    # Check if any node or form has tone tokens; count distinct tonal nodes with blind-bundle fallback
    tonal_nodes_from_forms: set[str] = set()
    for by_node in forms_by_concept.values():
        for nid, flist in by_node.items():
            if nid in tonal_nodes_from_forms:
                continue
            if any(is_chao_tone_token(tok) for f in flist for tok in f["tokens"]):
                tonal_nodes_from_forms.add(nid)
    has_chao_tokens = bool(tone_realizations) or bool(tonal_nodes_from_forms)
    tonal_node_count = len(tone_realizations) if tone_realizations else len(tonal_nodes_from_forms)

    internal_nodes = [n["id"] for n in tree["nodes"] if not n["is_leaf"]]
    leaf_nodes = [n["id"] for n in tree["nodes"] if n["is_leaf"]]

    distinct_stress_systems = sorted(
        {str(n["stress_system"]) for n in tree["nodes"] if n.get("stress_system")}
    )
    distinct_syllable_grammars = sorted(
        {
            f"{n['syllable_grammar']['label']} ({n['syllable_grammar']['max_onset']},{n['syllable_grammar']['max_coda']})"
            for n in tree["nodes"]
            if isinstance(n.get("syllable_grammar"), Mapping)
        }
    )
    leaves_with_stress_flag = [n for n in tree["nodes"] if n.get("is_leaf") and "stress_transcribed" in n]
    stress_transcribed_leaf_count = (
        sum(1 for n in leaves_with_stress_flag if n["stress_transcribed"])
        if leaves_with_stress_flag
        else None
    )
    total_prosody_shifts = sum(len(v) for v in branch_prosody_shifts.values())

    geo_radius = round(max(10.0, max_geo_dist * 1.12), 2) if geo_by_node else 10.0
    loan_fraction = round(loan_leaf_forms / total_leaf_forms, 4) if total_leaf_forms > 0 else 0.0
    validated_rate = round(validated_count / primary_rv_counted, 4) if primary_rv_counted > 0 else None
    underdetermined_rate = (
        round(underdetermined_count / primary_rv_counted, 4) if primary_rv_counted > 0 else None
    )

    payload: dict[str, Any] = {
        "schema_version": INSPECTOR_SCHEMA_VERSION,
        "family_id": family_id,
        "preset": str(manifest.get("preset", "unknown")),
        "seed": int(manifest.get("seed", 0)),
        "blind_mode": bool(manifest.get("blind_mode", True)),
        "is_blind_leaf_bundle": is_blind_leaf_bundle,
        "created_utc": str(manifest.get("created_utc", "")),
        "generator_version": str(manifest.get("generator_version", "")),
        "dataset_sha256": manifest.get("dataset_sha256"),
        **({"blind_leaf_id_map": blind_leaf_id_map, "true_to_blind_leaf_map": true_to_blind_leaf_map} if blind_leaf_id_map else {}),
        "summary": {
            "num_leaves": len(leaf_nodes) or len(languages_rows),
            "num_internal_nodes": len(internal_nodes),
            "num_concepts": len(concept_order),
            "num_forms": total_leaf_forms,
            "root_depth_ky": round(float(tree["root_depth_ky"]), 3),
            "morphology_profile": morphology_profile,
            "loan_count": loan_leaf_forms,
            "loan_fraction": loan_fraction,
            "is_tonal": has_chao_tokens,
            "tonal_node_count": tonal_node_count,
            "num_rules": len(all_rules_raw),
            "num_events": len(events_compact),
            "island_jump_count": island_jump_count,
            "validated_target_rate": validated_rate,
            "underdetermined_rate": underdetermined_rate,
            "has_paradigms": bool(paradigms_by_concept) or bool(cldf_paradigms_rows),
            "paradigm_cell_min": paradigm_cell_min,
            "paradigm_cell_max": paradigm_cell_max,
            "paradigm_feature_gains": total_feature_gains,
            "paradigm_feature_losses": total_feature_losses,
            "paradigm_class_splits": total_class_splits,
            "has_rule_extensions": bool(rext_by_branch_rule),
            "prosody_shift_count": total_prosody_shifts,
            **({"stress_systems": distinct_stress_systems} if distinct_stress_systems else {}),
            **({"syllable_grammars": distinct_syllable_grammars} if distinct_syllable_grammars else {}),
            **(
                {"stress_transcribed_leaf_count": stress_transcribed_leaf_count}
                if stress_transcribed_leaf_count is not None
                else {}
            ),
            **({"tone_meta": family_tone_meta} if family_tone_meta else {}),
            **(
                {
                    "typology_tail_event_count": len(typology_tail_events),
                    "leaf_tail_tag_count": sum(len(v) for v in leaf_tail_tags.values()),
                }
                if (typology_tail_events or leaf_tail_tags)
                else {}
            ),
        },
        **(
            {
                "typology_tail_events": {
                    "events": typology_tail_events,
                    "leaf_tail_tags": leaf_tail_tags,
                }
            }
            if typology_tail_file
            else {}
        ),
        "tree": tree,
        "geography_domain": {"radius": geo_radius},
        "phoneme_classes": phoneme_classes,
        "branch_rules": dict(rules_by_branch),
        "events": events_compact,
        "loans": loans_list,
        "concepts": [concept_meta[cid] for cid in concept_order],
        "forms": {cid: dict(by_node) for cid, by_node in forms_by_concept.items()},
        "derivation_steps": derivation_steps_by_concept,
        "paradigms": {
            "profile": morphology_profile,
            "concepts": [cid for cid in concept_order if cid in paradigms_by_concept],
            "by_concept": paradigms_by_concept,
        },
        "oracle": {
            "regimes": oracle_regimes,
            "views": oracle_views,
            "summaries": oracle_summaries,
            "records": oracle_records,
            "internal_nodes": internal_nodes,
        },
    }

    if submissions:
        _attach_submissions_to_family(payload, submissions)
    return payload


def extract_multi_family_payload(
    bundle_dirs: Sequence[Path | str],
    *,
    submissions: Sequence[Path | str | tuple[str, Path | str]] | None = None,
) -> dict[str, Any]:
    """Extract and combine one or more SynthPhylo bundle directories into a multi-family payload.

    When ``submissions`` is provided, each entry may be:
    - ``<path_to_run_dir_or_submission_json>`` (auto-matched by ``dataset_id == family_id``,
      or 1:1 positional fallback when ``len(submissions) == len(bundle_dirs)``)
    - ``<family_id>=<path>`` (explicit target family)
    - ``<family_id>:<label>=<path>`` (explicit target family + custom run label)
    - ``<label>=<path>`` (custom run label with auto-matching)
    """
    if not bundle_dirs:
        raise ValueError("At least one bundle directory is required")
    families: list[dict[str, Any]] = []
    orig_ids: list[str] = []
    seen_ids: set[str] = set()
    for raw_dir in bundle_dirs:
        fam = extract_family_view_payload(raw_dir)
        orig_fid = fam["family_id"]
        fid = orig_fid
        if fid in seen_ids:
            suffix = 2
            while f"{fid}_{suffix}" in seen_ids:
                suffix += 1
            fam["family_id"] = f"{fid}_{suffix}"
            fid = fam["family_id"]
        seen_ids.add(fid)
        families.append(fam)
        orig_ids.append(orig_fid)

    if submissions:
        fam_by_id: dict[str, int] = {f["family_id"]: idx for idx, f in enumerate(families)}
        orig_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, ofid in enumerate(orig_ids):
            orig_to_indices[ofid].append(idx)

        per_family_artifacts: dict[int, list[dict[str, Any]]] = defaultdict(list)
        unmatched: list[tuple[int, dict[str, Any]]] = []

        for sub_idx, raw_spec in enumerate(submissions):
            prefix, path = parse_submission_spec(raw_spec)
            target_idx: int | None = None
            custom_label: str | None = None

            if prefix:
                if ":" in prefix:
                    cand_fam, cand_lbl = prefix.split(":", 1)
                    if cand_fam in fam_by_id:
                        target_idx = fam_by_id[cand_fam]
                        custom_label = cand_lbl.strip() or None
                    elif len(orig_to_indices.get(cand_fam, ())) == 1:
                        target_idx = orig_to_indices[cand_fam][0]
                        custom_label = cand_lbl.strip() or None
                    else:
                        custom_label = prefix
                elif prefix in fam_by_id:
                    target_idx = fam_by_id[prefix]
                elif len(orig_to_indices.get(prefix, ())) == 1:
                    target_idx = orig_to_indices[prefix][0]
                else:
                    custom_label = prefix

            artifacts = load_submission_artifacts(path, label=custom_label)

            if target_idx is None:
                ds_id = str(artifacts.get("dataset_id") or "").strip()
                if ds_id in fam_by_id:
                    target_idx = fam_by_id[ds_id]
                elif len(orig_to_indices.get(ds_id, ())) == 1:
                    target_idx = orig_to_indices[ds_id][0]
                elif artifacts.get("eval_benchmark_path"):
                    bname = Path(str(artifacts["eval_benchmark_path"])).name
                    if bname in fam_by_id:
                        target_idx = fam_by_id[bname]
                    elif len(orig_to_indices.get(bname, ())) == 1:
                        target_idx = orig_to_indices[bname][0]

            if target_idx is not None:
                per_family_artifacts[target_idx].append(artifacts)
            else:
                unmatched.append((sub_idx, artifacts))

        if unmatched:
            # Positional 1:1 fallback when all submissions are unmatched and counts match families
            if len(unmatched) == len(families) and not per_family_artifacts:
                for fam_idx, (_sidx, artifacts) in enumerate(unmatched):
                    per_family_artifacts[fam_idx].append(artifacts)
            elif len(families) == 1:
                for _sidx, artifacts in unmatched:
                    per_family_artifacts[0].append(artifacts)
            else:
                avail = ", ".join(f["family_id"] for f in families)
                bad = ", ".join(
                    f"{a['label']} (dataset_id={a['dataset_id'] or '?'})"
                    for _, a in unmatched
                )
                raise ValueError(
                    f"Could not match submission(s) [{bad}] to any family [{avail}]. "
                    "Pass explicit '<family_id>=<path>' to disambiguate."
                )

        for fam_idx, art_list in per_family_artifacts.items():
            fam = families[fam_idx]
            reconstructions: list[dict[str, Any]] = []
            seen_sub_ids: set[str] = set()
            for art in art_list:
                base_id = str(art["label"])
                sub_id = base_id
                if sub_id in seen_sub_ids:
                    suffix = 2
                    while f"{base_id}_{suffix}" in seen_sub_ids:
                        suffix += 1
                    sub_id = f"{base_id}_{suffix}"
                seen_sub_ids.add(sub_id)
                reconstructions.append(
                    extract_reconstruction_payload(
                        fam,
                        art,
                        parse_newick_fn=parse_newick_tree,
                        submission_id=sub_id,
                    )
                )
            if reconstructions:
                fam["reconstructions"] = reconstructions

    return {
        "schema_version": INSPECTOR_SCHEMA_VERSION,
        "families": families,
    }


__all__ = [
    "INSPECTOR_SCHEMA_VERSION",
    "extract_family_view_payload",
    "extract_multi_family_payload",
    "parse_newick_tree",
]
