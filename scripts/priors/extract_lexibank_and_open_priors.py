#!/usr/bin/env python3
"""Extract clean empirical summaries from Lexibank, WOLD, Concepticon, CLICS3, BDPROTO, PHOIBLE 2.0, CLTS, and tono_db.

Outputs to .cache/extracted_sources/:
  - lexibank_phonotactics.json
  - concept_and_colex_priors.json
  - inventory_priors.json
  - tonogenesis_priors.json

Default mode uses full cross-linguistic coverage (0 held-out datasets / clades)
because downstream SynthPhylo evaluation is strictly on synthetic families.
Pass ``--holdout-datasets`` / ``--holdout-clades`` (or ``--preset-holdouts benchmark-v1``)
to exclude specific real-language datasets and Glottolog clades when training
from-scratch models evaluated on real-language benchmarks.

Strict guardrails:
  - Read-only access to /Users/acraev/Work/cognate-reconstruction/data/lexibank/
  - Zero lingpy imports (GPL-3.0)
  - Always filters FormTable.Loan==true, non-empty Borrowing, loans.csv/borrowings.csv,
    CognateTable.Doubt==true, FormTable.Doubt==true, and tokens containing '/' or '<?>'.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import re
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from conlang_cognate_generation.phonology.features import (  # noqa: E402
    ALL_BIPA_SEGMENTS,
    BIPA_INVENTORY,
    canonicalize_bipa_token,
)
RAW_DIR = REPO_ROOT / ".cache" / "raw_sources"
OUT_DIR = REPO_ROOT / ".cache" / "extracted_sources"
LEXIBANK_ROOT = Path("/Users/acraev/Work/cognate-reconstruction/data/lexibank")

LEGACY_HOLDOUT_DATASETS: frozenset[str] = frozenset({
    "walworthpolynesian",
    "hillburmish",
    "iecor",
    "meloniromance",
    "saenkoromance",
})

LEGACY_HOLDOUT_CLADES: tuple[str, ...] = (
    "Indo-European",
    "Romance",
    "Polynesian",
    "Burmish",
    "Lolo-Burmese",
)

# Default holdouts are empty (full cross-linguistic coverage).
DEFAULT_HOLDOUT_DATASETS: frozenset[str] = frozenset()
DEFAULT_HOLDOUT_CLADES: tuple[str, ...] = ()

_AMBIGUOUS_UNCODED_FAMILIES = frozenset({"", "indo-european", "sino-tibetan", "austronesian"})


@dataclass(frozen=True)
class CladeHoldoutSpec:
    """Configurable clade-level holdout filter (empty by default)."""

    clades: tuple[str, ...] = ()
    glottolog_nodes: frozenset[str] = frozenset()
    keyword_re: re.Pattern[str] | None = None
    drops_ids_austronesian: bool = False
    drops_ids_sino_tibetan: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.clades

    def matches_text(self, text: str) -> bool:
        if self.keyword_re is None or not text:
            return False
        return bool(self.keyword_re.search(text))

    def drops_ids_family(self, family: str) -> bool:
        if self.is_empty:
            return False
        if family == "Austronesian" and self.drops_ids_austronesian:
            return True
        if family == "Sino-Tibetan" and self.drops_ids_sino_tibetan:
            return True
        return False


def parse_csv_arg(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated CLI flag into a deduplicated tuple of non-empty items."""
    if not raw or not raw.strip():
        return ()
    seen: list[str] = []
    for part in raw.split(","):
        item = part.strip()
        if item and item not in seen:
            seen.append(item)
    return tuple(seen)


def build_clade_holdout_spec(clades: Sequence[str]) -> CladeHoldoutSpec:
    """Compile a CladeHoldoutSpec from requested clade names (empty => no holdouts)."""
    cleaned = tuple(dict.fromkeys(c.strip() for c in clades if c and c.strip()))
    if not cleaned:
        return CladeHoldoutSpec()

    glottolog_nodes: set[str] = set()
    regex_parts: list[str] = []
    drops_ids_an = False
    drops_ids_st = False

    for clade in cleaned:
        low = clade.lower()
        glottolog_nodes.add(low)
        if low in {"indo-european", "indoeuropean"}:
            glottolog_nodes.add("indo-european")
            regex_parts.extend(["indo-european", "indoeuropean"])
        elif low == "polynesian":
            regex_parts.append(r"(?<!malayo-)polynesian")
            drops_ids_an = True
        elif low == "austronesian":
            regex_parts.append("austronesian")
            drops_ids_an = True
        elif low in {"burmish", "lolo-burmese", "loloish"}:
            glottolog_nodes.update({"burmish", "lolo-burmese", "loloish"})
            regex_parts.extend(["burmish", "lolo-burmese", "loloish"])
            drops_ids_st = True
        elif low == "sino-tibetan":
            regex_parts.append("sino-tibetan")
            drops_ids_st = True
        else:
            regex_parts.append(re.escape(low))

    unique_parts = list(dict.fromkeys(regex_parts))
    pattern = re.compile(r"\b(" + "|".join(unique_parts) + r")\b", re.IGNORECASE)
    return CladeHoldoutSpec(
        clades=cleaned,
        glottolog_nodes=frozenset(glottolog_nodes),
        keyword_re=pattern,
        drops_ids_austronesian=drops_ids_an,
        drops_ids_sino_tibetan=drops_ids_st,
    )

SUPERSCRIPT_CHAO_RE = re.compile(r"^[⁰¹²³⁴⁵⁶⁷⁸⁹˥˦˧˨˩]+$")
VOWEL_CHARS = frozenset("aeiouyøɛœɔɑɒʌɤɯɨʉɪʊəɐɜɞæɿʅᴀᴇ")
CONSONANT_CHARS = frozenset(
    "pbtdʈɖcɟkɡqɢʔmɱnɳɲŋɴʙrʀⱱɾɽɸβfvθðszʃʒʂʐçʝxɣχʁħʕhɦɬɮʋɹɻjɰlɭʎʟ"
    "ɓɗʄɠʛʘǀǃǂǁʦʣʧʤʨʥwɥʍɧ"
)
BOUNDARY_TOKENS = frozenset({"+", "-", "_", "#"})
IGNORED_PROSODIC_MARKERS = frozenset({"ˈ", "ˌ", ".", "|", "‖"})


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _is_true(val: str | None) -> bool:
    if val is None:
        return False
    return val.strip().lower() in {"true", "1", "yes", "t", "y"}


def _quantiles(vals: list[float] | list[int]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _load_glottolog_tree() -> dict[str, tuple[str, str]]:
    """Load Glottolog languoid parent map {id: (parent_id, name)} from raw cache."""
    tree: dict[str, tuple[str, str]] = {}
    path = RAW_DIR / "tono_db" / "languoid.csv"
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tree[row["id"].strip()] = (row["parent_id"].strip(), row["name"].strip())
    return tree


def _is_glottolog_holdout(
    gcode: str,
    tree: dict[str, tuple[str, str]],
    holdout_spec: CladeHoldoutSpec,
) -> bool:
    """Return True if Glottocode descends from any requested holdout clade."""
    if holdout_spec.is_empty:
        return False
    cur = gcode.strip()
    seen: set[str] = set()
    while cur and cur in tree and cur not in seen:
        seen.add(cur)
        parent, name = tree[cur]
        if name.lower() in holdout_spec.glottolog_nodes:
            return True
        cur = parent
    return False


def _is_holdout_clade(
    name: str,
    root_family: str = "",
    subfamily: str = "",
    *,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> bool:
    if holdout_spec.is_empty:
        return False
    blob = " ".join(x for x in (name, root_family, subfamily) if x)
    return holdout_spec.matches_text(blob)


def _is_holdout_language(
    gcode: str,
    tree: dict[str, tuple[str, str]],
    *labels: str,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> bool:
    """Combined Glottolog ancestry walk + clade-keyword holdout check (False when holdouts empty)."""
    if holdout_spec.is_empty:
        return False
    if gcode and _is_glottolog_holdout(gcode, tree, holdout_spec):
        return True
    blob = " ".join(x for x in labels if x)
    return holdout_spec.matches_text(blob)


def _classify_dataset_languages(
    lcsv_path: Path,
    glottolog_tree: dict[str, tuple[str, str]],
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> tuple[set[str], set[str]]:
    """Return ``(kept_lang_ids, holdout_lang_ids)`` for one Lexibank ``languages.csv``."""
    rows: list[dict[str, str]] = []
    with lcsv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if holdout_spec.is_empty:
        kept_all = {(row.get("ID") or "").strip() for row in rows if (row.get("ID") or "").strip()}
        return kept_all, set()

    direct_holdout: set[str] = set()
    for row in rows:
        lid = (row.get("ID") or "").strip()
        if not lid:
            continue
        gc = (row.get("Glottocode") or "").strip()
        if _is_holdout_language(
            gc,
            glottolog_tree,
            row.get("Name") or "",
            row.get("Family") or "",
            row.get("SubGroup") or "",
            row.get("Subgroup") or "",
            row.get("Glottolog_Name") or "",
            holdout_spec=holdout_spec,
        ):
            direct_holdout.add(lid)

    has_any_holdout = bool(direct_holdout)
    kept: set[str] = set()
    holdout: set[str] = set(direct_holdout)
    for row in rows:
        lid = (row.get("ID") or "").strip()
        if not lid or lid in direct_holdout:
            continue
        gc = (row.get("Glottocode") or "").strip()
        fam_low = (row.get("Family") or "").strip().lower()
        # In any dataset containing holdout-clade languages, conservatively exclude uncoded
        # languages lacking a valid Glottocode unless their Family is explicitly non-holdout.
        if has_any_holdout and (not gc or gc not in glottolog_tree) and fam_low in _AMBIGUOUS_UNCODED_FAMILIES:
            holdout.add(lid)
        else:
            kept.add(lid)
    return kept, holdout


def _renormalize_templates(items: list[tuple[str, int]]) -> list[dict[str, Any]]:
    """Renormalize retained CV template counts so probabilities sum strictly to 1.0."""
    total = sum(v for _, v in items)
    if total <= 0:
        return []
    out = [
        {"skeleton": k, "count": v, "prob": round(v / total, 6)}
        for k, v in items
    ]
    drift = round(1.0 - sum(x["prob"] for x in out), 6)
    if out and abs(drift) > 0.0:
        out[0]["prob"] = round(out[0]["prob"] + drift, 6)
    return out


def load_clts_sound_types() -> dict[str, str]:
    """Map NFC grapheme -> CLTS TYPE (consonant/vowel/diphthong/tone/marker)."""
    mapping: dict[str, str] = {}
    path = RAW_DIR / "clts" / "sounds.tsv"
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            g = nfc(row.get("GRAPHEME", "").strip())
            t = row.get("TYPE", "").strip().lower()
            if g and t and g not in mapping:
                mapping[g] = t
    return mapping


def classify_segment(tok: str, clts_types: dict[str, str]) -> str:
    """Classify an NFC BIPA segment token into C, V, T (tone), B (boundary), or M (marker)."""
    if tok in BOUNDARY_TOKENS:
        return "B"
    if tok in IGNORED_PROSODIC_MARKERS:
        return "M"
    if SUPERSCRIPT_CHAO_RE.match(tok):
        return "T"
    t = clts_types.get(tok)
    if t in {"consonant", "cluster"}:
        return "C"
    if t in {"vowel", "diphthong"}:
        return "V"
    if t == "tone":
        return "T"
    if t == "marker":
        return "M"
    # Fallback via decomposed base characters (zero lingpy!)
    nfd = unicodedata.normalize("NFD", tok)
    bases = [c for c in nfd if unicodedata.category(c)[0] != "M"]
    if not bases:
        return "M"
    if any(c in VOWEL_CHARS for c in bases) and not any(c in CONSONANT_CHARS for c in bases):
        return "V"
    if any(c in CONSONANT_CHARS for c in bases):
        return "C"
    # Tone contour digits/letters
    if all(c in "⁰¹²³⁴⁵⁶⁷⁸⁹˥˦˧˨˩HLMR" for c in bases):
        return "T"
    return "C"


def _glottolog_root_family(
    gcode: str,
    tree: dict[str, tuple[str, str]],
    cache: dict[str, str],
) -> str:
    if not gcode or gcode not in tree:
        return ""
    if gcode in cache:
        return cache[gcode]
    cur = gcode
    seen: set[str] = set()
    last_name = tree[cur][1]
    while cur and cur in tree and cur not in seen:
        seen.add(cur)
        parent, name = tree[cur]
        last_name = name
        if not parent or parent not in tree:
            break
        cur = parent
    cache[gcode] = last_name
    return last_name


def _canonicalize_lexibank_bipa_aliased(tok: str) -> str | None:
    """Map a Lexibank C/V token onto ``BIPA_INVENTORY`` with typological canonicalization aliases.

    Aliases applied:
    - Strip leading glued stress markers ``ˈ`` / ``ˌ`` (``ˈd -> d``, ``ˈa -> a``).
    - Alias IPA ``ɡ`` (U+0261) -> ASCII ``g`` (U+0067).
    - Alias dental nasal ``n̪`` -> ``n``.
    - Normalize prenasalized place prefix mismatches (``ⁿb -> ᵐb``, ``ⁿg -> ᵑg``, ``ᵐd -> ⁿd``, etc.).
    """
    s = tok.lstrip("ˈˌ")
    if not s:
        return None
    if "ɡ" in s:
        s = s.replace("ɡ", "g")
    if "n\u032a" in s:
        s = s.replace("n\u032a", "n")
    if len(s) >= 2 and s[0] in ("ⁿ", "ᵐ", "ᵑ"):
        rest = s[1:]
        if rest.startswith(("p", "b", "pf", "bv", "f", "v")):
            s = "ᵐ" + rest
        elif rest.startswith(("k", "g", "q", "ɢ", "x", "ɣ")):
            s = "ᵑ" + rest
        elif rest.startswith(("t", "d", "s", "z", "ʃ", "ʒ", "ts", "dz", "tʃ", "dʒ", "tɬ", "dɮ", "ʈ", "ɖ")):
            s = "ⁿ" + rest
    try:
        canon = canonicalize_bipa_token(s)
    except (TypeError, ValueError):
        return None
    return canon if canon in BIPA_INVENTORY else None


# ---------------------------------------------------------------------------
# (a) Lexibank Phonotactics & Cognate Structure
# ---------------------------------------------------------------------------
def extract_lexibank_phonotactics(
    clts_types: dict[str, str],
    glottolog_tree: dict[str, tuple[str, str]],
    *,
    holdout_datasets: frozenset[str] = DEFAULT_HOLDOUT_DATASETS,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    mode_desc = (
        "full cross-linguistic coverage, 0 holdouts"
        if (not holdout_datasets and holdout_spec.is_empty)
        else f"{len(holdout_datasets)} holdout datasets, {len(holdout_spec.clades)} holdout clades"
    )
    print(f"[1/4] Extracting Lexibank phonotactics ({mode_desc})...")
    dataset_dirs = sorted(
        p for p in LEXIBANK_ROOT.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "lexibank-analysed" and (p / "cldf" / "forms.csv").exists()
    )

    stats = {
        "datasets_total_with_forms": len(dataset_dirs),
        "holdout_datasets": sorted(holdout_datasets),
        "holdout_clades": list(holdout_spec.clades),
        "datasets_scanned_non_holdout": 0,
        "datasets_fully_excluded_by_glottolog": 0,
        "datasets_with_segments": 0,
        "datasets_with_cognates": 0,
        "holdout_languages_excluded": 0,
        "kept_languages_total": 0,
        "raw_forms_seen": 0,
        "filtered_holdout_clade_forms": 0,
        "filtered_loan_flag": 0,
        "filtered_borrowing_nonempty": 0,
        "filtered_loans_or_borrowings_table": 0,
        "filtered_form_doubt": 0,
        "filtered_cognate_doubt_only": 0,
        "filtered_empty_segments": 0,
        "filtered_slash_or_unk": 0,
        "clean_segmented_forms": 0,
        "clean_forms_with_tone": 0,
        "clean_forms_with_morpheme_boundary": 0,
    }

    # Strict-BIPA + aliased compact corpus for phonotactic-priors-v2 (Model B/C + donor envelopes)
    sym_list = list(ALL_BIPA_SEGMENTS)
    sym_to_id = {s: i for i, s in enumerate(sym_list)}
    is_vowel_arr = np.array([BIPA_INVENTORY[s]["syllabic"] == "+" for s in sym_list], dtype=bool)
    benchmark_holdout_spec = build_clade_holdout_spec(LEGACY_HOLDOUT_CLADES)
    root_fam_cache: dict[str, str] = {}
    strict_cache: dict[str, str | None] = {}
    alias_cache: dict[str, str | None] = {}

    def _map_strict_raw(tok: str) -> str | None:
        hit = strict_cache.get(tok, "__MISS__")
        if hit != "__MISS__":
            return hit  # type: ignore[return-value]
        try:
            c = canonicalize_bipa_token(tok)
        except Exception:
            c = None
        res = c if (c is not None and c in BIPA_INVENTORY) else None
        strict_cache[tok] = res
        return res

    def _map_aliased(tok: str) -> str | None:
        hit = alias_cache.get(tok, "__MISS__")
        if hit != "__MISS__":
            return hit  # type: ignore[return-value]
        res = _canonicalize_lexibank_bipa_aliased(tok)
        alias_cache[tok] = res
        return res

    v2_toks = bytearray()
    v2_word_lens: list[int] = []
    v2_word_doc_ids: list[int] = []
    v2_word_has_morph: list[int] = []
    v2_doc_meta: list[dict[str, Any]] = []
    v2_doc_key_to_id: dict[tuple[str, str], int] = {}
    v2_strict_unaliased_words = 0
    v2_aliased_words = 0
    v2_recovered_by_aliases = 0

    word_seg_lengths: Counter[int] = Counter()
    word_cv_lengths: Counter[int] = Counter()
    morpheme_counts: Counter[int] = Counter()
    morpheme_cv_lengths: Counter[int] = Counter()
    word_cv_skeletons: Counter[str] = Counter()
    morph_cv_skeletons: Counter[str] = Counter()

    seg_freq_all: Counter[str] = Counter()
    seg_freq_init: Counter[str] = Counter()
    seg_freq_medial: Counter[str] = Counter()
    seg_freq_final: Counter[str] = Counter()
    tone_freq: Counter[str] = Counter()
    consonant_freq: Counter[str] = Counter()
    vowel_freq: Counter[str] = Counter()

    # Synonymy & split-cognate stats across datasets with cognate annotations
    synonymy_cell_counts: Counter[int] = Counter()  # forms per (lang, param)
    split_cog_cell_counts: Counter[int] = Counter()  # distinct cogsets per (lang, param)
    cogset_concept_spans: Counter[int] = Counter()  # distinct concepts per cogset

    # Non-holdout Lexibank cognacy turnover per Concepticon_ID (for de-contaminated stability_gamma)
    cid_rel_turnovers: dict[str, list[float]] = defaultdict(list)

    for ds_dir in dataset_dirs:
        ds_name = ds_dir.name
        if ds_name in holdout_datasets:
            continue
        cldf_dir = ds_dir / "cldf"

        # 0. Optional Glottolog ancestry + clade-keyword filtering on languages.csv
        lcsv_path = cldf_dir / "languages.csv"
        kept_lang_ids: set[str] = set()
        holdout_lang_ids: set[str] = set()
        lang_meta_ds: dict[str, dict[str, Any]] = {}
        if lcsv_path.exists():
            kept_lang_ids, holdout_lang_ids = _classify_dataset_languages(
                lcsv_path, glottolog_tree, holdout_spec
            )
            _, bench_holdout_lids = _classify_dataset_languages(
                lcsv_path, glottolog_tree, benchmark_holdout_spec
            )
            with lcsv_path.open(encoding="utf-8", newline="") as lf:
                for lrow in csv.DictReader(lf):
                    lid_m = (lrow.get("ID") or "").strip()
                    if not lid_m:
                        continue
                    gc_m = (lrow.get("Glottocode") or "").strip()
                    fam_m = (lrow.get("Family") or "").strip()
                    rfam_m = _glottolog_root_family(gc_m, glottolog_tree, root_fam_cache) if gc_m else ""
                    if not rfam_m:
                        rfam_m = fam_m if fam_m else f"__DS__:{ds_name}"
                    is_bench = (ds_name in LEGACY_HOLDOUT_DATASETS) or (lid_m in bench_holdout_lids)
                    lang_meta_ds[lid_m] = {
                        "glottocode": gc_m,
                        "name": (lrow.get("Name") or lid_m).strip(),
                        "family_root": rfam_m,
                        "is_benchmark_holdout": is_bench,
                    }
            stats["holdout_languages_excluded"] += len(holdout_lang_ids)
            stats["kept_languages_total"] += len(kept_lang_ids)
            if holdout_lang_ids and not kept_lang_ids:
                stats["datasets_fully_excluded_by_glottolog"] += 1
                continue

        stats["datasets_scanned_non_holdout"] += 1

        # Map Parameter_ID -> Concepticon_ID for non-holdout cognacy turnover estimation
        param_to_cid: dict[str, str] = {}
        pcsv_path = cldf_dir / "parameters.csv"
        if pcsv_path.exists():
            with pcsv_path.open(encoding="utf-8", newline="") as f:
                for prow in csv.DictReader(f):
                    pid = (prow.get("ID") or "").strip()
                    cid = (prow.get("Concepticon_ID") or "").strip()
                    if pid and cid:
                        param_to_cid[pid] = cid

        # 1. Check borrowings.csv / loans.csv
        loan_form_ids: set[str] = set()
        loan_cogset_ids: set[str] = set()
        for fname in ("borrowings.csv", "loans.csv"):
            fpath = cldf_dir / fname
            if fpath.exists():
                with fpath.open(encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        for col in ("Target_Form_ID", "Form_ID"):
                            if row.get(col):
                                loan_form_ids.add(row[col].strip())
                        if row.get("Cognateset_ID"):
                            loan_cogset_ids.add(row["Cognateset_ID"].strip())

        # 2. Read cognates.csv if present (tracking Doubt==true and Cognateset_ID per Form_ID)
        cog_path = cldf_dir / "cognates.csv"
        form_to_cogsets: dict[str, set[str]] = defaultdict(set)
        doubt_only_forms: set[str] = set()
        non_doubt_forms: set[str] = set()
        has_cognates_table = cog_path.exists()
        if has_cognates_table:
            with cog_path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                rows_seen = 0
                for row in reader:
                    rows_seen += 1
                    fid = row.get("Form_ID", "").strip()
                    cid = row.get("Cognateset_ID", "").strip()
                    if not fid:
                        continue
                    if _is_true(row.get("Doubt")):
                        doubt_only_forms.add(fid)
                    else:
                        if cid:
                            form_to_cogsets[fid].add(cid)
                        non_doubt_forms.add(fid)
                if rows_seen > 0:
                    stats["datasets_with_cognates"] += 1
        doubt_only_forms -= non_doubt_forms

        # 3. Scan forms.csv
        ds_has_segs = False
        cell_forms: dict[tuple[str, str], int] = defaultdict(int)
        cell_cogsets: dict[tuple[str, str], set[str]] = defaultdict(set)
        cogset_concepts: dict[str, set[str]] = defaultdict(set)
        ds_cid_langs: dict[str, set[str]] = defaultdict(set)
        ds_cid_cogsets: dict[str, set[str]] = defaultdict(set)
        has_form_cognacy_col = False

        with (cldf_dir / "forms.csv").open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            has_form_cognacy_col = "Cognacy" in fieldnames and not has_cognates_table
            for row in reader:
                stats["raw_forms_seen"] += 1
                lid = row.get("Language_ID", "").strip()
                if holdout_lang_ids and (lid in holdout_lang_ids or (kept_lang_ids and lid not in kept_lang_ids)):
                    stats["filtered_holdout_clade_forms"] += 1
                    continue
                fid = row.get("ID", "").strip()
                if _is_true(row.get("Loan")):
                    stats["filtered_loan_flag"] += 1
                    continue
                if row.get("Borrowing", "").strip():
                    stats["filtered_borrowing_nonempty"] += 1
                    continue
                if fid in loan_form_ids:
                    stats["filtered_loans_or_borrowings_table"] += 1
                    continue
                if _is_true(row.get("Doubt")):
                    stats["filtered_form_doubt"] += 1
                    continue
                if fid in doubt_only_forms:
                    stats["filtered_cognate_doubt_only"] += 1
                    continue

                f_cogs = set(form_to_cogsets.get(fid, set()))
                if has_form_cognacy_col and row.get("Cognacy", "").strip():
                    f_cogs.add(row["Cognacy"].strip())
                if f_cogs and f_cogs.issubset(loan_cogset_ids):
                    stats["filtered_loans_or_borrowings_table"] += 1
                    continue

                pid = row.get("Parameter_ID", "").strip()
                if lid and pid and f_cogs and pid in param_to_cid:
                    cid_key = param_to_cid[pid]
                    ds_cid_langs[cid_key].add(lid)
                    ds_cid_cogsets[cid_key].update(f_cogs)

                segs_raw = row.get("Segments", "").strip()
                if not segs_raw:
                    stats["filtered_empty_segments"] += 1
                    continue
                if "/" in segs_raw or "<?>" in segs_raw:
                    stats["filtered_slash_or_unk"] += 1
                    continue

                raw_tokens = [nfc(t) for t in segs_raw.split() if t]
                if not raw_tokens:
                    stats["filtered_empty_segments"] += 1
                    continue

                ds_has_segs = True
                stats["clean_segmented_forms"] += 1

                # Classify tokens
                classes = [classify_segment(t, clts_types) for t in raw_tokens]
                has_tone = any(c == "T" for c in classes)
                has_bound = any(t == "+" for t in raw_tokens)
                if has_tone:
                    stats["clean_forms_with_tone"] += 1
                if has_bound:
                    stats["clean_forms_with_morpheme_boundary"] += 1

                # Word segmental tokens (C/V only, excluding boundaries/tones/markers)
                cv_tokens = [(t, c) for t, c in zip(raw_tokens, classes) if c in ("C", "V")]
                word_seg_lengths[len(raw_tokens)] += 1

                if cv_tokens:
                    word_cv_lengths[len(cv_tokens)] += 1
                    skel = "".join(c for _, c in cv_tokens)
                    word_cv_skeletons[skel] += 1
                    if len(cv_tokens) == 1:
                        seg_freq_init[cv_tokens[0][0]] += 1
                    else:
                        seg_freq_init[cv_tokens[0][0]] += 1
                        seg_freq_final[cv_tokens[-1][0]] += 1
                        for t, _ in cv_tokens[1:-1]:
                            seg_freq_medial[t] += 1

                    # Record strict-BIPA + aliased token sequence for phonotactic-priors-v2
                    v2_ids: list[int] = []
                    all_aliased_ok = True
                    all_strict_ok = True
                    for t, _ in cv_tokens:
                        ms = _map_strict_raw(t)
                        if ms is not None:
                            v2_ids.append(sym_to_id[ms])
                        else:
                            all_strict_ok = False
                            ma = _map_aliased(t)
                            if ma is not None:
                                v2_ids.append(sym_to_id[ma])
                            else:
                                all_aliased_ok = False
                                break
                    if all_aliased_ok and v2_ids:
                        v2_aliased_words += 1
                        if all_strict_ok:
                            v2_strict_unaliased_words += 1
                        else:
                            v2_recovered_by_aliases += 1
                        dkey = (ds_name, lid)
                        did = v2_doc_key_to_id.get(dkey)
                        if did is None:
                            did = len(v2_doc_meta)
                            v2_doc_key_to_id[dkey] = did
                            linfo = lang_meta_ds.get(
                                lid,
                                {
                                    "glottocode": "",
                                    "name": lid,
                                    "family_root": f"__DS__:{ds_name}",
                                    "is_benchmark_holdout": ds_name in LEGACY_HOLDOUT_DATASETS,
                                },
                            )
                            v2_doc_meta.append(
                                {
                                    "doc_id": did,
                                    "dataset": ds_name,
                                    "lang_id": lid,
                                    "glottocode": linfo["glottocode"],
                                    "name": linfo["name"],
                                    "family_root": linfo["family_root"],
                                    "is_benchmark_holdout": bool(linfo["is_benchmark_holdout"]),
                                }
                            )
                        v2_toks.extend(np.asarray(v2_ids, dtype=np.uint16).tobytes())
                        v2_word_lens.append(len(v2_ids))
                        v2_word_doc_ids.append(did)
                        v2_word_has_morph.append(1 if has_bound else 0)

                for t, c in zip(raw_tokens, classes):
                    if c == "T":
                        tone_freq[t] += 1
                    elif c == "C":
                        consonant_freq[t] += 1
                        seg_freq_all[t] += 1
                    elif c == "V":
                        vowel_freq[t] += 1
                        seg_freq_all[t] += 1

                # Morpheme split on '+'
                morphs: list[list[tuple[str, str]]] = [[]]
                for t, c in zip(raw_tokens, classes):
                    if t == "+":
                        morphs.append([])
                    elif c in ("C", "V"):
                        morphs[-1].append((t, c))
                non_empty_morphs = [m for m in morphs if m]
                if non_empty_morphs:
                    morpheme_counts[len(non_empty_morphs)] += 1
                    for m in non_empty_morphs:
                        morpheme_cv_lengths[len(m)] += 1
                        morph_cv_skeletons["".join(c for _, c in m)] += 1

                # Synonymy & split-cognate tracking
                if lid and pid:
                    cell_forms[(lid, pid)] += 1
                    if f_cogs:
                        cell_cogsets[(lid, pid)].update(f_cogs)
                        for cid in f_cogs:
                            cogset_concepts[cid].add(pid)

        if ds_has_segs:
            stats["datasets_with_segments"] += 1

        # Compute within-dataset relative cognacy turnover across non-holdout languages
        ds_raw_turnovers: dict[str, float] = {}
        for cid_key, langs_set in ds_cid_langs.items():
            if len(langs_set) >= 3:
                n_l = len(langs_set)
                n_c = len(ds_cid_cogsets[cid_key])
                ds_raw_turnovers[cid_key] = max(0.0, float(n_c - 1) / float(n_l - 1))
        if len(ds_raw_turnovers) >= 10:
            ds_med = float(np.median(list(ds_raw_turnovers.values())))
            if ds_med > 1e-6:
                for cid_key, raw_t in ds_raw_turnovers.items():
                    cid_rel_turnovers[cid_key].append(raw_t / ds_med)

        for cnt in cell_forms.values():
            synonymy_cell_counts[cnt] += 1
        for cset in cell_cogsets.values():
            split_cog_cell_counts[len(cset)] += 1
        for pids in cogset_concepts.values():
            cogset_concept_spans[len(pids)] += 1

    lexibank_turnover: dict[str, dict[str, Any]] = {}
    for cid_key, vals in sorted(cid_rel_turnovers.items()):
        if len(vals) >= 2:
            lexibank_turnover[cid_key] = {
                "n_datasets": len(vals),
                "mean_relative_turnover": round(float(np.mean(vals)), 5),
                "median_relative_turnover": round(float(np.median(vals)), 5),
            }

    total_clean = stats["clean_segmented_forms"]
    total_syn_cells = sum(synonymy_cell_counts.values())
    multi_form_cells = sum(v for k, v in synonymy_cell_counts.items() if k > 1)
    total_cog_cells = sum(split_cog_cell_counts.values())
    split_cog_cells = sum(v for k, v in split_cog_cell_counts.items() if k > 1)
    total_cogsets = sum(cogset_concept_spans.values())
    multi_concept_cogsets = sum(v for k, v in cogset_concept_spans.items() if k > 1)

    # Expand quantiles compactly via histogram
    def hist_quantiles(counter: Counter[int]) -> dict[str, float]:
        tot = sum(counter.values())
        if tot == 0:
            return {"n": 0}
        items = sorted(counter.items())
        mean = sum(k * v for k, v in items) / tot
        var = sum(v * (k - mean) ** 2 for k, v in items) / tot
        def pct(q: float) -> float:
            target = q * tot
            cum = 0
            for k, v in items:
                cum += v
                if cum >= target:
                    return float(k)
            return float(items[-1][0])
        return {
            "n": tot,
            "mean": round(mean, 4),
            "sd": round(var ** 0.5, 4),
            "min": float(items[0][0]),
            "p10": pct(0.10),
            "p25": pct(0.25),
            "p50": pct(0.50),
            "p75": pct(0.75),
            "p90": pct(0.90),
            "max": float(items[-1][0]),
        }

    out = {
        "stats": stats,
        "tone_form_rate": round(stats["clean_forms_with_tone"] / max(total_clean, 1), 5),
        "polymorphemic_form_rate": round(stats["clean_forms_with_morpheme_boundary"] / max(total_clean, 1), 5),
        "word_segment_length_dist": {
            "summary": hist_quantiles(word_seg_lengths),
            "histogram": {str(k): v for k, v in sorted(word_seg_lengths.items()) if k <= 30},
        },
        "word_cv_length_dist": {
            "summary": hist_quantiles(word_cv_lengths),
            "histogram": {str(k): v for k, v in sorted(word_cv_lengths.items()) if 1 <= k <= 25},
        },
        "morpheme_count_dist": {
            "summary": hist_quantiles(morpheme_counts),
            "histogram": {str(k): v for k, v in sorted(morpheme_counts.items()) if 1 <= k <= 10},
        },
        "morpheme_cv_length_dist": {
            "summary": hist_quantiles(morpheme_cv_lengths),
            "histogram": {str(k): v for k, v in sorted(morpheme_cv_lengths.items()) if 1 <= k <= 20},
        },
        "top_word_cv_skeletons": _renormalize_templates(word_cv_skeletons.most_common(120)),
        "top_morpheme_cv_skeletons": _renormalize_templates(morph_cv_skeletons.most_common(100)),
        "positional_bipa_frequencies": {
            "unique_consonants": len(consonant_freq),
            "unique_vowels": len(vowel_freq),
            "unique_tones": len(tone_freq),
            "top_consonants": [{"segment": k, "count": v} for k, v in consonant_freq.most_common(200)],
            "top_vowels": [{"segment": k, "count": v} for k, v in vowel_freq.most_common(120)],
            "top_tones": [{"segment": k, "count": v} for k, v in tone_freq.most_common(60)],
            "top_initial": [{"segment": k, "count": v} for k, v in seg_freq_init.most_common(150)],
            "top_medial": [{"segment": k, "count": v} for k, v in seg_freq_medial.most_common(150)],
            "top_final": [{"segment": k, "count": v} for k, v in seg_freq_final.most_common(150)],
        },
        "synonymy_and_cognate_rates": {
            "total_language_concept_cells": total_syn_cells,
            "multi_form_synonymy_cells": multi_form_cells,
            "synonymy_rate": round(multi_form_cells / max(total_syn_cells, 1), 5),
            "forms_per_cell_histogram": {str(k): v for k, v in sorted(synonymy_cell_counts.items()) if k <= 10},
            "total_cognate_tagged_cells": total_cog_cells,
            "split_cognate_cells": split_cog_cells,
            "split_cognate_rate": round(split_cog_cells / max(total_cog_cells, 1), 5),
            "total_cognate_sets": total_cogsets,
            "multi_concept_cognate_sets": multi_concept_cogsets,
            "cross_concept_cognate_rate": round(multi_concept_cogsets / max(total_cogsets, 1), 5),
        },
    }
    (OUT_DIR / "lexibank_phonotactics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Persist compact strict-BIPA + aliased corpus for phonotactic-priors-v2 compilation
    toks_arr = np.frombuffer(bytes(v2_toks), dtype=np.uint16).copy()
    lens_arr = np.asarray(v2_word_lens, dtype=np.uint16)
    offsets_arr = np.zeros(len(lens_arr) + 1, dtype=np.int64)
    np.cumsum(lens_arr, out=offsets_arr[1:])
    doc_ids_arr = np.asarray(v2_word_doc_ids, dtype=np.int32)
    morph_arr = np.asarray(v2_word_has_morph, dtype=np.uint8)
    doc_wc = np.bincount(doc_ids_arr, minlength=len(v2_doc_meta)) if len(v2_doc_meta) > 0 else np.zeros(0, dtype=np.int64)
    for idx_d, dmeta in enumerate(v2_doc_meta):
        dmeta["n_words"] = int(doc_wc[idx_d])
    np.savez(
        OUT_DIR / "lexibank_phonotactics_v2_corpus.npz",
        toks=toks_arr,
        offsets=offsets_arr,
        lens=lens_arr,
        doc_ids=doc_ids_arr,
        has_morph=morph_arr,
        is_vowel=is_vowel_arr,
    )
    v2_meta_payload = {
        "sym_list": sym_list,
        "alias_recovery": {
            "strict_unaliased_words": int(v2_strict_unaliased_words),
            "aliased_total_words": int(v2_aliased_words),
            "additional_words_recovered_by_aliases": int(v2_recovered_by_aliases),
        },
        "doculect_meta": v2_doc_meta,
    }
    (OUT_DIR / "lexibank_phonotactics_v2_meta.json").write_text(
        json.dumps(v2_meta_payload, separators=(",", ":"), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"    -> lexibank_phonotactics.json ({total_clean:,} clean forms across "
        f"{stats['datasets_with_segments']} datasets; {stats['filtered_holdout_clade_forms']:,} holdout-clade forms excluded; "
        f"{len(lexibank_turnover):,} concepts with Lexibank cognacy turnover; "
        f"v2 aliased BIPA corpus: {v2_aliased_words:,} words, +{v2_recovered_by_aliases:,} recovered via aliases)"
    )
    return out, lexibank_turnover


# ---------------------------------------------------------------------------
# (b) Non-Holdout WOLD + Lexibank Cognacy Turnover + Filtered CLICS3 Concept & Colex Priors
# ---------------------------------------------------------------------------
def _map_pos_class(sem_cat: str, pagel_pos: str = "") -> str:
    s = (sem_cat or pagel_pos or "").strip().lower()
    if "noun" in s or "person/thing" in s or s == "n.":
        return "Noun"
    if "verb" in s or "action/process" in s or s == "v.":
        return "Verb"
    if "adj" in s or "property" in s:
        return "Adjective"
    if "function" in s or "pron" in s or "prep" in s or "conj" in s or "num" in s or "misc" in s:
        return "Function/Closed"
    return "Other"


def extract_concept_and_colex_priors(
    glottolog_tree: dict[str, tuple[str, str]],
    lexibank_turnover: dict[str, dict[str, Any]],
    *,
    holdout_datasets: frozenset[str] = DEFAULT_HOLDOUT_DATASETS,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    mode_lbl = "full cross-linguistic" if (not holdout_datasets and holdout_spec.is_empty) else "non-holdout"
    print(f"[2/4] Extracting {mode_lbl} WOLD + Lexibank turnover + CLICS3 priors...")

    # 1. WOLD languages (all 41 by default; excludes requested holdout clades when specified)
    wold_dir = LEXIBANK_ROOT / "wold" / "cldf"
    kept_wold_langs, holdout_wold_langs = _classify_dataset_languages(
        wold_dir / "languages.csv", glottolog_tree, holdout_spec
    )

    param_loan_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [loan_true, total]
    param_lang_borrowed: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    param_lang_age: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    param_lang_simplicity: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    with (wold_dir / "forms.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lid = (row.get("Language_ID") or "").strip()
            if lid not in kept_wold_langs:
                continue
            pid = (row.get("Parameter_ID") or "").strip()
            if not pid:
                continue
            param_loan_counts[pid][1] += 1
            if _is_true(row.get("Loan")):
                param_loan_counts[pid][0] += 1
            raw_b = (row.get("Borrowed_score") or "").strip()
            if raw_b:
                param_lang_borrowed[pid][lid].append(float(raw_b))
            raw_a = (row.get("Age_score") or "").strip()
            if raw_a:
                param_lang_age[pid][lid].append(float(raw_a))
            raw_s = (row.get("Simplicity_score") or "").strip()
            if raw_s:
                param_lang_simplicity[pid][lid].append(float(raw_s))

    def _mean_across_langs(lang_map: dict[str, list[float]]) -> float | None:
        if not lang_map:
            return None
        per_lang = [sum(vals) / len(vals) for vals in lang_map.values() if vals]
        if not per_lang:
            return None
        return float(sum(per_lang) / len(per_lang))

    concepts: list[dict[str, Any]] = []
    pos_groups: dict[str, list[dict[str, float]]] = defaultdict(list)

    with (wold_dir / "parameters.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["ID"].strip()
            cid = (row.get("Concepticon_ID") or "").strip()
            sem_cat = (row.get("Semantic_category") or "").strip()
            pos_class = _map_pos_class(sem_cat)

            b_score = _mean_across_langs(param_lang_borrowed.get(pid, {}))
            a_score = _mean_across_langs(param_lang_age.get(pid, {}))
            s_score = _mean_across_langs(param_lang_simplicity.get(pid, {}))

            l_cnt, t_cnt = param_loan_counts.get(pid, [0, 0])
            emp_loan_rate = round(l_cnt / t_cnt, 5) if t_cnt > 0 else None
            turnover_info = lexibank_turnover.get(cid, {})

            entry = {
                "wold_id": pid,
                "concepticon_id": cid or None,
                "gloss": row.get("Concepticon_Gloss", "") or row.get("Name", ""),
                "pos_class": pos_class,
                "semantic_category": sem_cat,
                "semantic_field": (row.get("Semantic_field") or "").strip(),
                "core_list": _is_true(row.get("Core_list")),
                "wold_non_holdout_langs": len(param_lang_borrowed.get(pid, {})),
                "wold_borrowed_score": round(b_score, 5) if b_score is not None else None,
                "wold_age_score": round(a_score, 5) if a_score is not None else None,
                "wold_simplicity_score": round(s_score, 5) if s_score is not None else None,
                "wold_empirical_loan_rate": emp_loan_rate,
                "lexibank_relative_turnover": turnover_info.get("mean_relative_turnover"),
                "lexibank_turnover_datasets": turnover_info.get("n_datasets", 0),
            }
            concepts.append(entry)

            if b_score is not None and a_score is not None:
                pos_groups[pos_class].append({
                    "borrowed_score": b_score,
                    "age_score": a_score,
                    "emp_loan_rate": emp_loan_rate if emp_loan_rate is not None else b_score,
                })

    pos_distributions: dict[str, Any] = {}
    for pos_class, items in sorted(pos_groups.items()):
        pos_distributions[pos_class] = {
            "count": len(items),
            "proportion": round(len(items) / max(len(concepts), 1), 5),
            "wold_borrowed_score": _quantiles([x["borrowed_score"] for x in items]),
            "wold_age_score": _quantiles([x["age_score"] for x in items]),
            "empirical_loan_rate": _quantiles([x["emp_loan_rate"] for x in items]),
        }

    # 2. lexibank-analysed (optionally filtered by holdout datasets / clades)
    la_dir = LEXIBANK_ROOT / "lexibank-analysed" / "cldf"
    non_holdout_la_langs: set[str] = set()
    with (la_dir / "languages.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ds = (row.get("Dataset") or "").strip()
            if ds in holdout_datasets:
                continue
            gc = (row.get("Glottocode") or "").strip()
            if _is_holdout_language(
                gc,
                glottolog_tree,
                row.get("Name") or "",
                row.get("Family") or "",
                row.get("Glottolog_Name") or "",
                holdout_spec=holdout_spec,
            ):
                continue
            non_holdout_la_langs.add(row["ID"].strip())

    colex_feature_counts: dict[str, Counter[str]] = defaultdict(Counter)
    with (la_dir / "lexicon-values.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lid = row.get("Language_ID", "").strip()
            if lid not in non_holdout_la_langs:
                continue
            pid = row.get("Parameter_ID", "").strip()
            val = row.get("Value", "").strip()
            if pid not in ("concepts", "forms", "senses") and val:
                colex_feature_counts[pid][val] += 1

    la_colex_rates: dict[str, Any] = {}
    for feat, cnts in sorted(colex_feature_counts.items()):
        tot = sum(cnts.values())
        la_colex_rates[feat] = {"total_langs": tot, "value_counts": dict(cnts)}

    # 3. CLICS3 (network-3-families.gml) optionally filtered by holdout datasets / clades
    # Build (dataset, language_id) -> is_holdout lookup across all Lexibank languages.csv
    lexibank_lang_holdout: dict[tuple[str, str], bool] = {}
    if not holdout_spec.is_empty:
        for ds_dir in LEXIBANK_ROOT.iterdir():
            lcsv = ds_dir / "cldf" / "languages.csv"
            if ds_dir.is_dir() and not ds_dir.name.startswith(".") and lcsv.exists():
                kept_ds, holdout_ds = _classify_dataset_languages(lcsv, glottolog_tree, holdout_spec)
                for lid in kept_ds:
                    lexibank_lang_holdout[(ds_dir.name, lid)] = False
                for lid in holdout_ds:
                    lexibank_lang_holdout[(ds_dir.name, lid)] = True

    with zipfile.ZipFile(RAW_DIR / "clics3" / "clics3-network.gml.zip") as zf:
        with zf.open("graphs/network-3-families.gml") as gf:
            gml_text = gf.read().decode("utf-8")
    g_raw = nx.parse_gml(gml_text)

    g = nx.Graph()
    for n, nd in g_raw.nodes(data=True):
        g.add_node(
            n,
            ConcepticonId=str(nd.get("ConcepticonId", "")),
            Gloss=str(nd.get("Gloss", "")),
            Category=str(nd.get("Category", "")),
        )

    clics_wofam_kept = 0
    clics_wofam_excluded = 0
    for u, v, ed in g_raw.edges(data=True):
        fams: set[str] = set()
        langs: set[str] = set()
        for item in str(ed.get("wofam", "")).split(";"):
            parts = item.split("/")
            if len(parts) < 5:
                continue
            ds_lang = parts[3]
            fam = parts[4]
            if "-" in ds_lang:
                ds, lid = ds_lang.split("-", 1)
            else:
                ds, lid = ds_lang, ""
            if ds in holdout_datasets or (not holdout_spec.is_empty and holdout_spec.matches_text(fam)):
                clics_wofam_excluded += 1
                continue
            if (ds, lid) in lexibank_lang_holdout:
                if lexibank_lang_holdout[(ds, lid)]:
                    clics_wofam_excluded += 1
                    continue
            elif ds == "ids" and holdout_spec.drops_ids_family(fam):
                # ids lacks local per-language Glottocodes; conservatively drop families containing holdout clades.
                clics_wofam_excluded += 1
                continue
            fams.add(fam)
            langs.add(ds_lang)
            clics_wofam_kept += 1
        if len(fams) >= 3:
            g.add_edge(u, v, FamilyWeight=len(fams), LanguageWeight=len(langs))

    g.remove_nodes_from(list(nx.isolates(g)))

    # Greedy modularity communities for colexification cluster affinities
    communities = list(nx.algorithms.community.greedy_modularity_communities(g, weight="FamilyWeight"))
    node_to_cluster: dict[str, int] = {}
    cluster_summaries: list[dict[str, Any]] = []
    for c_idx, comm in enumerate(communities):
        cids = []
        glosses = []
        cats = Counter()
        for n in comm:
            node_to_cluster[n] = c_idx
            nd = g.nodes[n]
            cid = str(nd.get("ConcepticonId", ""))
            if cid:
                cids.append(cid)
            if nd.get("Gloss"):
                glosses.append(str(nd["Gloss"]))
            if nd.get("Category"):
                cats[str(nd["Category"])] += 1
        cluster_summaries.append({
            "cluster_id": c_idx,
            "size": len(comm),
            "dominant_category": cats.most_common(1)[0][0] if cats else "Other",
            "concepticon_ids": sorted(cids),
            "sample_glosses": sorted(glosses)[:12],
        })

    # Category-to-category transition weights, cluster adjacency, and top concept pairs
    cat_trans: Counter[tuple[str, str]] = Counter()
    adj_weights: dict[int, Counter[int]] = defaultdict(Counter)
    top_edges: list[dict[str, Any]] = []
    for u, v, ed in g.edges(data=True):
        fw = int(ed.get("FamilyWeight", 1))
        lw = int(ed.get("LanguageWeight", 1))
        cu_cat = _map_pos_class(str(g.nodes[u].get("Category", "")))
        cv_cat = _map_pos_class(str(g.nodes[v].get("Category", "")))
        a, b = sorted((cu_cat, cv_cat))
        cat_trans[(a, b)] += fw
        cl_u = node_to_cluster.get(u)
        cl_v = node_to_cluster.get(v)
        if cl_u is not None and cl_v is not None and cl_u != cl_v:
            adj_weights[cl_u][cl_v] += fw
            adj_weights[cl_v][cl_u] += fw
        top_edges.append({
            "u_concepticon": str(g.nodes[u].get("ConcepticonId", "")),
            "u_gloss": str(g.nodes[u].get("Gloss", "")),
            "v_concepticon": str(g.nodes[v].get("ConcepticonId", "")),
            "v_gloss": str(g.nodes[v].get("Gloss", "")),
            "family_weight": fw,
            "language_weight": lw,
        })
    top_edges.sort(key=lambda x: (-x["family_weight"], -x["language_weight"]))

    cluster_adjacency: dict[str, dict[str, float]] = {}
    for cu, nbrs in sorted(adj_weights.items()):
        tot = float(sum(nbrs.values()))
        if tot > 0:
            cluster_adjacency[str(cu)] = {
                str(cv): round(w / tot, 5)
                for cv, w in nbrs.most_common()
            }

    out = {
        "wold_concept_count": len(concepts),
        "wold_non_holdout_languages": len(kept_wold_langs),
        "wold_holdout_languages_excluded": sorted(holdout_wold_langs),
        "lexibank_turnover_mapped_count": sum(1 for c in concepts if c["lexibank_relative_turnover"] is not None),
        "pos_class_distributions": pos_distributions,
        "lexibank_analysed_non_holdout_langs": len(non_holdout_la_langs),
        "lexibank_analysed_colex_features": la_colex_rates,
        "clics3_summary": {
            "nodes": g.number_of_nodes(),
            "edges": g.number_of_edges(),
            "cluster_count": len(cluster_summaries),
            "wofam_kept": clics_wofam_kept,
            "wofam_holdout_excluded": clics_wofam_excluded,
            "category_pair_family_weights": {f"{a}--{b}": w for (a, b), w in cat_trans.most_common()},
            "clusters": cluster_summaries,
            "cluster_adjacency": cluster_adjacency,
            "top_colexification_pairs": top_edges[:250],
        },
        "concepts": concepts,
    }
    (OUT_DIR / "concept_and_colex_priors.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"    -> concept_and_colex_priors.json ({len(concepts)} concepts from {len(kept_wold_langs)} WOLD langs, "
        f"{out['lexibank_turnover_mapped_count']} mapped to Lexibank cognacy turnover, "
        f"{g.number_of_nodes()} CLICS3 nodes / {g.number_of_edges()} edges / {len(cluster_summaries)} clusters)"
    )
    return out


# ---------------------------------------------------------------------------
# (c) BDPROTO + PHOIBLE 2.0 Inventory Size & Series Distributions
# ---------------------------------------------------------------------------
def extract_inventory_priors(
    glottolog_tree: dict[str, tuple[str, str]],
    *,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    print("[3/4] Extracting BDPROTO + PHOIBLE 2.0 inventory & series distributions...")

    # Load PHOIBLE parameter features keyed by NFC segment Value/Name
    phoible_params: dict[str, dict[str, str]] = {}
    phoible_feats_by_seg: dict[str, dict[str, str]] = {}
    with (RAW_DIR / "phoible" / "parameters.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["ID"].strip()
            seg = nfc(row["Name"].strip())
            phoible_params[pid] = row
            if seg not in phoible_feats_by_seg:
                phoible_feats_by_seg[seg] = row

    def classify_series(seg: str, p_row: dict[str, str] | None) -> set[str]:
        tags: set[str] = set()
        if p_row:
            sc = p_row.get("SegmentClass", "")
            tags.add(f"class:{sc}")
            if sc == "consonant":
                if p_row.get("continuant") == "-" and p_row.get("sonorant") == "-" and p_row.get("periodicGlottalSource") == "+":
                    tags.add("voiced_stop")
                if p_row.get("continuant") == "-" and p_row.get("sonorant") == "-" and p_row.get("spreadGlottis") == "+":
                    tags.add("aspirated_stop")
                if p_row.get("raisedLarynxEjective") == "+":
                    tags.add("ejective")
                if p_row.get("loweredLarynxImplosive") == "+":
                    tags.add("implosive")
                if p_row.get("click") == "+":
                    tags.add("click")
                if p_row.get("dorsal") == "+" and p_row.get("high") == "-" and p_row.get("back") == "+":
                    tags.add("uvular")
                if p_row.get("labial") == "+" and p_row.get("dorsal") == "+":
                    tags.add("labiovelar")
                if p_row.get("coronal") == "+" and p_row.get("anterior") == "-" and p_row.get("distributed") == "-":
                    tags.add("retroflex")
                if p_row.get("coronal") == "+" and p_row.get("distributed") == "+" and p_row.get("high") == "+":
                    tags.add("palatal")
                if p_row.get("lateral") == "+":
                    tags.add("lateral")
                if p_row.get("nasal") == "+":
                    tags.add("nasal_c")
            elif sc == "vowel":
                if p_row.get("nasal") == "+":
                    tags.add("nasal_vowel")
                if p_row.get("long") == "+":
                    tags.add("long_vowel")
                if p_row.get("front") == "+" and p_row.get("round") == "+":
                    tags.add("front_rounded_vowel")
        else:
            # Lightweight fallback for unmapped BDPROTO symbols
            if any(c in seg for c in VOWEL_CHARS):
                tags.add("class:vowel")
                if "\u0303" in unicodedata.normalize("NFD", seg):
                    tags.add("nasal_vowel")
                if "ː" in seg:
                    tags.add("long_vowel")
                if any(c in seg for c in ("y", "ø", "œ", "ʏ")):
                    tags.add("front_rounded_vowel")
            else:
                tags.add("class:consonant")
                if "ʰ" in seg:
                    tags.add("aspirated_stop")
                if "ʼ" in seg or "'" in seg:
                    tags.add("ejective")
                if any(c in seg for c in ("ɓ", "ɗ", "ʄ", "ɠ", "ʛ")):
                    tags.add("implosive")
                if any(c in seg for c in ("ʘ", "ǀ", "ǃ", "ǂ", "ǁ")):
                    tags.add("click")
                if any(c in seg for c in ("q", "ɢ", "χ", "ʁ", "ɴ")):
                    tags.add("uvular")
        return tags

    # --- BDPROTO ---
    bd_invs: dict[str, dict[str, Any]] = {}
    with (RAW_DIR / "bdproto" / "bdproto.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            bid = row["BdprotoID"].strip()
            phon = nfc(row.get("Phoneme", "").strip())
            if not bid or not phon or phon == "NA":
                continue
            if bid not in bd_invs:
                lname = row.get("LanguageName", "").strip()
                lfam = row.get("LanguageFamily", "").strip()
                lroot = row.get("LanguageFamilyRoot", "").strip()
                gc = row.get("Glottocode", "").strip()
                bd_invs[bid] = {
                    "bdproto_id": bid,
                    "language_name": lname,
                    "family": lfam,
                    "family_root": lroot,
                    "glottocode": gc,
                    "type": row.get("Type", "").strip(),
                    "inventory_type": row.get("InventoryType", "").strip().lower(),
                    "in_holdout_clade": _is_holdout_language(
                        gc, glottolog_tree, lname, lroot, lfam, holdout_spec=holdout_spec
                    ),
                    "phonemes": [],
                }
            bd_invs[bid]["phonemes"].append(phon)

    def summarize_inventories(records: list[dict[str, Any]]) -> dict[str, Any]:
        tot_sizes, c_sizes, v_sizes, t_sizes = [], [], [], []
        series_hits: Counter[str] = Counter()
        c_freq: Counter[str] = Counter()
        v_freq: Counter[str] = Counter()
        for rec in records:
            segs = list(dict.fromkeys(rec["phonemes"]))
            c_cnt = v_cnt = t_cnt = 0
            inv_tags: set[str] = set()
            for seg in segs:
                p_row = phoible_feats_by_seg.get(seg)
                tags = classify_series(seg, p_row)
                inv_tags.update(tags)
                if "class:tone" in tags:
                    t_cnt += 1
                elif "class:vowel" in tags:
                    v_cnt += 1
                    v_freq[seg] += 1
                else:
                    c_cnt += 1
                    c_freq[seg] += 1
            tot_sizes.append(c_cnt + v_cnt + t_cnt)
            c_sizes.append(c_cnt)
            v_sizes.append(v_cnt)
            t_sizes.append(t_cnt)
            for tag in inv_tags:
                if not tag.startswith("class:"):
                    series_hits[tag] += 1
        n_inv = max(len(records), 1)
        return {
            "inventory_count": len(records),
            "total_size": _quantiles(tot_sizes),
            "consonant_count": _quantiles(c_sizes),
            "vowel_count": _quantiles(v_sizes),
            "tone_count": _quantiles(t_sizes),
            "series_prevalence": {
                k: {"count": v, "rate": round(v / n_inv, 4)}
                for k, v in series_hits.most_common()
            },
            "top_consonants": [{"segment": k, "inventory_count": v, "rate": round(v / n_inv, 4)} for k, v in c_freq.most_common(120)],
            "top_vowels": [{"segment": k, "inventory_count": v, "rate": round(v / n_inv, 4)} for k, v in v_freq.most_common(60)],
        }

    bd_all = list(bd_invs.values())
    bd_non_holdout_all_type = [
        r for r in bd_all if not r["in_holdout_clade"] and r["inventory_type"] == "all"
    ]
    bd_non_holdout_any_type = [r for r in bd_all if not r["in_holdout_clade"]]

    # --- PHOIBLE 2.0 ---
    ph_langs: dict[str, dict[str, str]] = {}
    with (RAW_DIR / "phoible" / "languages.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ph_langs[row["ID"].strip()] = row

    ph_invs_meta: dict[str, dict[str, str]] = {}
    with (RAW_DIR / "phoible" / "inventories.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ph_invs_meta[row["ID"].strip()] = row

    ph_inv_segs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    ph_inv_lang: dict[str, str] = {}
    with (RAW_DIR / "phoible" / "values.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            iid = row["Inventory_ID"].strip()
            lid = row["Language_ID"].strip()
            pid = row["Parameter_ID"].strip()
            val = nfc(row["Value"].strip())
            ph_inv_lang[iid] = lid
            ph_inv_segs[iid].append((val, pid))

    def summarize_phoible(inv_ids: list[str]) -> dict[str, Any]:
        tot_s, c_s, v_s, t_s, cv_ratios = [], [], [], [], []
        series_hits: Counter[str] = Counter()
        c_freq: Counter[str] = Counter()
        v_freq: Counter[str] = Counter()
        for iid in inv_ids:
            meta = ph_invs_meta.get(iid, {})
            c_cnt = int(meta["count_consonants"]) if meta.get("count_consonants", "").isdigit() else 0
            v_cnt = int(meta["count_vowels"]) if meta.get("count_vowels", "").isdigit() else 0
            t_cnt = int(meta["count_tones"]) if meta.get("count_tones", "").isdigit() else 0
            tot_cnt = int(meta["count_phonemes"]) if meta.get("count_phonemes", "").isdigit() else (c_cnt + v_cnt + t_cnt)
            tot_s.append(tot_cnt)
            c_s.append(c_cnt)
            v_s.append(v_cnt)
            t_s.append(t_cnt)
            if v_cnt > 0:
                cv_ratios.append(c_cnt / v_cnt)

            inv_tags: set[str] = set()
            seen_c: set[str] = set()
            seen_v: set[str] = set()
            for seg, pid in ph_inv_segs[iid]:
                p_row = phoible_params.get(pid)
                tags = classify_series(seg, p_row)
                inv_tags.update(tags)
                if "class:consonant" in tags and seg not in seen_c:
                    seen_c.add(seg)
                    c_freq[seg] += 1
                elif "class:vowel" in tags and seg not in seen_v:
                    seen_v.add(seg)
                    v_freq[seg] += 1
            for tag in inv_tags:
                if not tag.startswith("class:"):
                    series_hits[tag] += 1
        n_inv = max(len(inv_ids), 1)
        return {
            "inventory_count": len(inv_ids),
            "total_size": _quantiles(tot_s),
            "consonant_count": _quantiles(c_s),
            "vowel_count": _quantiles(v_s),
            "tone_count": _quantiles(t_s),
            "cv_ratio": _quantiles(cv_ratios),
            "series_prevalence": {
                k: {"count": v, "rate": round(v / n_inv, 4)}
                for k, v in series_hits.most_common()
            },
            "top_consonants": [{"segment": k, "inventory_count": v, "rate": round(v / n_inv, 4)} for k, v in c_freq.most_common(120)],
            "top_vowels": [{"segment": k, "inventory_count": v, "rate": round(v / n_inv, 4)} for k, v in v_freq.most_common(60)],
        }

    ph_all_ids = sorted(ph_inv_segs.keys(), key=lambda x: int(x) if x.isdigit() else 0)
    ph_non_holdout_ids = []
    for iid in ph_all_ids:
        lang = ph_langs.get(ph_inv_lang[iid], {})
        if not _is_holdout_language(
            lang.get("Glottocode", ""),
            glottolog_tree,
            lang.get("Name", ""),
            lang.get("Family_Name", ""),
            holdout_spec=holdout_spec,
        ):
            ph_non_holdout_ids.append(iid)

    out = {
        "holdout_clade_keywords": list(holdout_spec.clades),
        "bdproto": {
            "non_holdout_clades": summarize_inventories(bd_non_holdout_all_type),
            "non_holdout_all_inventory_types_count": len(bd_non_holdout_any_type),
            "all_inventories_count": len(bd_all),
            "holdout_clades_flagged_count": sum(1 for r in bd_all if r["in_holdout_clade"]),
        },
        "phoible": {
            "non_holdout_clades": summarize_phoible(ph_non_holdout_ids),
            "all_inventories_count": len(ph_all_ids),
            "holdout_clades_flagged_count": len(ph_all_ids) - len(ph_non_holdout_ids),
        },
    }
    (OUT_DIR / "inventory_priors.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"    -> inventory_priors.json (BDPROTO included full={len(bd_non_holdout_all_type)}/{len(bd_all)}, PHOIBLE included={len(ph_non_holdout_ids)}/{len(ph_all_ids)})")
    return out


# ---------------------------------------------------------------------------
# (d) tono_db Empirical Trigger-to-Contour Counts
# ---------------------------------------------------------------------------
def extract_tonogenesis_priors(
    glottolog_tree: dict[str, tuple[str, str]],
    *,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    print("[4/4] Extracting tono_db empirical trigger-to-contour priors...")
    idx_by_id: dict[str, dict[str, str]] = {}
    with (RAW_DIR / "tono_db" / "Tonogenesis_Index.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            idx_by_id[row["ID"].strip()] = row

    events_all: list[dict[str, Any]] = []
    events_non_holdout: list[dict[str, Any]] = []

    with (RAW_DIR / "tono_db" / "Tonogenesis_Database.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            # Normalize trailing spaces in column names (e.g., "Tone ")
            clean_row = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
            if not clean_row.get("ID") and not clean_row.get("Type"):
                continue
            eid = clean_row.get("ID", "")
            meta = idx_by_id.get(eid, {})
            fam = meta.get("Family", "")
            gc = meta.get("Glottocode", "")
            lvar = clean_row.get("LanguageVariety", "") or meta.get("LanguageVariety", "")
            is_holdout = _is_holdout_language(gc, glottolog_tree, lvar, fam, holdout_spec=holdout_spec)
            rec = {**clean_row, "family": fam, "glottocode": gc, "in_holdout_clade": is_holdout}
            events_all.append(rec)
            if not is_holdout:
                events_non_holdout.append(rec)

    def summarize_tono(evs: list[dict[str, Any]]) -> dict[str, Any]:
        by_type: Counter[str] = Counter()
        by_ordering: Counter[str] = Counter()
        onset_triggers: Counter[tuple[str, str, str, str, str]] = Counter()
        coda_triggers: Counter[tuple[str, str, str, str, str]] = Counter()
        nucleus_triggers: Counter[tuple[str, str, str, str]] = Counter()
        effect_on_pitch: Counter[str] = Counter()
        contour_counts: Counter[str] = Counter()
        height_counts: Counter[str] = Counter()
        phonation_counts: Counter[str] = Counter()
        chao_counts: Counter[str] = Counter()

        for e in evs:
            etype = e.get("Type") or "unknown"
            by_type[etype] += 1
            if e.get("Ordering"):
                by_ordering[e["Ordering"].lower()] += 1
            height = e.get("Height") or "unspecified"
            contour = e.get("Contour") or "unspecified"
            phon = e.get("Phonation") or "none"
            eff = e.get("EffectOnPitch") or "unspecified"
            effect_on_pitch[eff] += 1
            height_counts[height] += 1
            contour_counts[contour] += 1
            phonation_counts[phon] += 1
            if e.get("ChaoNumerals"):
                chao_counts[e["ChaoNumerals"]] += 1

            if etype == "onset":
                key = (
                    e.get("OnsetManner") or "any",
                    e.get("OnsetVoicing") or "any",
                    e.get("OnsetAspiration") or "any",
                    height,
                    f"{contour}|{eff}|{phon}",
                )
                onset_triggers[key] += 1
            elif etype == "coda":
                key = (
                    e.get("CodaManner") or "any",
                    e.get("CodaGlottal") or "any",
                    e.get("CodaPhonation") or "any",
                    height,
                    f"{contour}|{eff}|{phon}",
                )
                coda_triggers[key] += 1
            elif etype in ("nucleus", "vowel", "rhyme", "syllable"):
                key4 = (
                    e.get("NucleusLength") or e.get("NucleusHeight") or e.get("NucleusATR") or "any",
                    height,
                    contour,
                    eff,
                )
                nucleus_triggers[key4] += 1

        return {
            "event_count": len(evs),
            "type_counts": dict(by_type.most_common()),
            "ordering_counts": dict(by_ordering.most_common()),
            "effect_on_pitch_counts": dict(effect_on_pitch.most_common()),
            "height_counts": dict(height_counts.most_common()),
            "contour_counts": dict(contour_counts.most_common()),
            "phonation_counts": dict(phonation_counts.most_common()),
            "chao_numeral_counts": dict(chao_counts.most_common()),
            "onset_trigger_to_contour": [
                {
                    "onset_manner": m,
                    "onset_voicing": v,
                    "onset_aspiration": a,
                    "tone_height": h,
                    "contour_effect_phonation": cep,
                    "count": cnt,
                }
                for (m, v, a, h, cep), cnt in onset_triggers.most_common()
            ],
            "coda_trigger_to_contour": [
                {
                    "coda_manner": m,
                    "coda_glottal": g,
                    "coda_phonation": p,
                    "tone_height": h,
                    "contour_effect_phonation": cep,
                    "count": cnt,
                }
                for (m, g, p, h, cep), cnt in coda_triggers.most_common()
            ],
            "nucleus_trigger_to_contour": [
                {
                    "nucleus_condition": nc,
                    "tone_height": h,
                    "contour": c,
                    "effect_on_pitch": ef,
                    "count": cnt,
                }
                for (nc, h, c, ef), cnt in nucleus_triggers.most_common()
            ],
        }

    out = {
        "total_events_all": len(events_all),
        "holdout_clade_events_flagged": len(events_all) - len(events_non_holdout),
        "non_holdout_clades": summarize_tono(events_non_holdout),
        "all_clades_reference": summarize_tono(events_all),
    }
    (OUT_DIR / "tonogenesis_priors.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"    -> tonogenesis_priors.json (included={len(events_non_holdout)}/{len(events_all)} events)")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract clean empirical summaries from Lexibank, WOLD, Concepticon, CLICS3, "
            "BDPROTO, PHOIBLE 2.0, CLTS, and tono_db. Defaults to full cross-linguistic "
            "coverage (0 held-out datasets / clades)."
        )
    )
    parser.add_argument(
        "--holdout-datasets",
        default="",
        help="Comma-separated Lexibank dataset directory names to exclude (default: empty = 0 holdouts).",
    )
    parser.add_argument(
        "--holdout-clades",
        default="",
        help="Comma-separated Glottolog/family clade names to exclude (default: empty = 0 holdouts).",
    )
    parser.add_argument(
        "--preset-holdouts",
        choices=("benchmark-v1",),
        default=None,
        help="Optional named holdout preset (e.g. 'benchmark-v1' reproduces the legacy 5-clade/5-dataset holdout).",
    )
    parser.add_argument(
        "--phonotactics-only",
        action="store_true",
        help="Re-extract only Lexibank phonotactics + v2 BIPA corpus (leaving WOLD/CLICS3/BDPROTO/PHOIBLE/tono_db caches intact).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    ds_list = list(parse_csv_arg(args.holdout_datasets))
    clade_list = list(parse_csv_arg(args.holdout_clades))
    if args.preset_holdouts == "benchmark-v1":
        for d in sorted(LEGACY_HOLDOUT_DATASETS):
            if d not in ds_list:
                ds_list.append(d)
        for c in LEGACY_HOLDOUT_CLADES:
            if c not in clade_list:
                clade_list.append(c)

    holdout_datasets = frozenset(ds_list)
    holdout_spec = build_clade_holdout_spec(clade_list)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    glottolog_tree = _load_glottolog_tree()
    clts_types = load_clts_sound_types()
    _, lexibank_turnover = extract_lexibank_phonotactics(
        clts_types,
        glottolog_tree,
        holdout_datasets=holdout_datasets,
        holdout_spec=holdout_spec,
    )
    if args.phonotactics_only:
        print("PHONOTACTICS EXTRACTION COMPLETE.")
        return
    extract_concept_and_colex_priors(
        glottolog_tree,
        lexibank_turnover,
        holdout_datasets=holdout_datasets,
        holdout_spec=holdout_spec,
    )
    extract_inventory_priors(glottolog_tree, holdout_spec=holdout_spec)
    extract_tonogenesis_priors(glottolog_tree, holdout_spec=holdout_spec)
    print("ALL EXTRACTION COMPLETE.")


if __name__ == "__main__":
    main()
