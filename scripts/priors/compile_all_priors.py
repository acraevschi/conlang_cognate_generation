#!/usr/bin/env python3
"""Step 2C: Programmatic Verification & Empirical Compilation of All Priors.

Performs 5 verification checks and compiles compact, de-contaminated empirical
prior tables into ``src/conlang_cognate_generation/data/priors/*.json`` plus
``.cache/diachronica_extractions/audit_summary.json``.

Usage:
    conda run -n llm_reconstruction python -m scripts.priors.compile_all_priors
    # or:
    conda run -n llm_reconstruction python scripts/priors/compile_all_priors.py
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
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
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from conlang_cognate_generation.phonology.features import (  # noqa: E402
    BIPA_INVENTORY,
    CHAO_DIGITS,
    FEATURE_NAMES,
    STANDARD_NATURAL_CLASSES,
    canonicalize_bipa_token,
    get_feature_vector,
    is_chao_tone_token,
    is_known_bipa_segment,
    is_valid_bipa_token,
)
from conlang_cognate_generation.phonology.phonotactics import (  # noqa: E402
    CCC_FEAT_NAMES,
    PHONOTACTIC_CONTEXTS,
    SPLIT_ONSET_DIGRAPH_ARTIFACTS,
    build_phi_matrix,
    classify_coda_cc,
    classify_onset_cc,
    compute_ccc_features,
    compute_psi_batch,
    compute_symbol_props,
    fit_bilinear_maxent,
    lbfgs_minimize,
    rel_names_for_ctx,
)
from conlang_cognate_generation.schemas.common import PartOfSpeech, RuleFamily  # noqa: E402
from shard_schema import ShardExtractionOutput  # noqa: E402

CACHE_DIR = REPO_ROOT / ".cache"
RAW_DIR = CACHE_DIR / "raw_sources"
EXTRACTED_DIR = CACHE_DIR / "extracted_sources"
SHARDS_DIR = CACHE_DIR / "diachronica_shards"
EXTRACTIONS_DIR = CACHE_DIR / "diachronica_extractions"
PRIORS_OUT_DIR = SRC_ROOT / "conlang_cognate_generation" / "data" / "priors"

LEGACY_HELD_OUT_DATASETS: tuple[str, ...] = (
    "walworthpolynesian",
    "hillburmish",
    "iecor",
    "meloniromance",
    "saenkoromance",
)

LEGACY_HELD_OUT_DIACHRONICA_CLADES: tuple[str, ...] = (
    "Indo-European",
    "Romance",
    "Polynesian",
    "Burmish",
    "Lolo-Burmese",
)

# Default holdouts are empty (full cross-linguistic coverage for synthetic-only evaluation).
DEFAULT_HELD_OUT_DATASETS: tuple[str, ...] = ()
DEFAULT_HELD_OUT_DIACHRONICA_CLADES: tuple[str, ...] = ()

# Non-family duplicate meta-index appendix at the back of index-diachronica.tex.
# ALWAYS excluded regardless of --holdout-clades!
_META_APPENDIX_HEADINGS = frozenset(
    {
        "meta_appendix",
        "vowel shifts",
        "most-wanted sound changes",
    }
)


@dataclass(frozen=True)
class CladeHoldoutSpec:
    """Configurable clade-level holdout matcher for Diachronica, BDPROTO, PHOIBLE, and tono_db."""

    clades: tuple[str, ...] = ()
    top_headings: frozenset[str] = frozenset()
    diachronica_path_re: re.Pattern[str] | None = None
    glottolog_nodes: frozenset[str] = frozenset()
    lang_keyword_re: re.Pattern[str] | None = None

    @property
    def is_empty(self) -> bool:
        return not self.clades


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
    """Compile a CladeHoldoutSpec from requested clade names (empty => 0 real clades held out)."""
    cleaned = tuple(dict.fromkeys(c.strip() for c in clades if c and c.strip()))
    if not cleaned:
        return CladeHoldoutSpec()

    top_headings: set[str] = set()
    diach_parts: list[str] = []
    glottolog_nodes: set[str] = set()
    lang_parts: list[str] = []

    for clade in cleaned:
        low = clade.lower()
        top_headings.add(low)
        glottolog_nodes.add(low)
        if low in {"indo-european", "indoeuropean"}:
            top_headings.add("indo-european")
            glottolog_nodes.add("indo-european")
            lang_parts.extend(["indo-european", "indoeuropean"])
            diach_parts.extend(
                [
                    "indo-european",
                    "indoeuropean",
                    "romance",
                    "latin",
                    "french",
                    "italian",
                    "spanish",
                    "portuguese",
                    "catalan",
                    "romanian",
                    "greek",
                    "english",
                    "germanic",
                    "slavic",
                    "celtic",
                    "anatolian",
                    "armenian",
                    "tocharian",
                    "sanskrit",
                    "avestan",
                ]
            )
        elif low == "romance":
            lang_parts.append("romance")
            diach_parts.extend(
                [
                    "romance",
                    "latin",
                    "french",
                    "italian",
                    "spanish",
                    "portuguese",
                    "catalan",
                    "romanian",
                ]
            )
        elif low == "polynesian":
            lang_parts.append(r"(?<!malayo-)polynesian")
            diach_parts.extend(
                [
                    r"(?<!malayo-)polynesian",
                    "luangiua",
                    r"hawai['’]?ian",
                    "samoan",
                    "tongan",
                    "maori",
                    "tahitian",
                    "marquesan",
                    "rarotongan",
                    "niuean",
                    "rapa nui",
                ]
            )
        elif low in {"burmish", "lolo-burmese", "loloish"}:
            glottolog_nodes.update({"burmish", "lolo-burmese", "loloish"})
            lang_parts.extend(["burmish", "lolo-burmese", "loloish"])
            diach_parts.extend(["burmish", "lolo-burmese", "loloish"])
        else:
            esc = re.escape(low)
            lang_parts.append(esc)
            diach_parts.append(esc)

    diach_re = re.compile(r"\b(" + "|".join(dict.fromkeys(diach_parts)) + r")\b", re.IGNORECASE)
    lang_re = re.compile(r"\b(" + "|".join(dict.fromkeys(lang_parts)) + r")\b", re.IGNORECASE)
    return CladeHoldoutSpec(
        clades=cleaned,
        top_headings=frozenset(top_headings),
        diachronica_path_re=diach_re,
        glottolog_nodes=frozenset(glottolog_nodes),
        lang_keyword_re=lang_re,
    )

# Non-contrastive phonetic diacritics stripped only as a fallback when the raw form
# is not directly in the 737-segment compositional BIPA closure.
_FALLBACK_STRIP_DIACRITICS = frozenset(
    {
        "\u031f",  # plus sign below (advanced)
        "\u0320",  # minus sign below (retracted)
        "\u033a",  # inverted bridge below (apical)
        "\u033b",  # square below (laminal)
        "\u031d",  # up tack below (raised)
        "\u031e",  # down tack below (lowered)
        "\u0318",  # left tack below (ATR)
        "\u0319",  # right tack below (RTR)
        "\u0308",  # diaeresis (centralized)
        "\u0306",  # breve (extra-short)
        "\u0301",  # acute (high tone/stress)
        "\u0300",  # grave (low tone)
        "\u0304",  # macron
        "\u030c",  # caron
        "\u0302",  # circumflex
        "\u032f",  # inverted breve below (non-syllabic)
        "\u0329",  # vertical line below (syllabic)
        "\u032a",  # bridge below (dental — kept when in BIPA_INVENTORY e.g. t̪/d̪)
        "\u031a",  # left angle above (no audible release)
        "\u0348",  # double vertical line below (fortis)
        "\u0349",  # left angle below (lenis)
        "\u031c",  # left half ring below
        "\u0339",  # right half ring below
        "\u033c",  # seagull below
        "\u030b",  # double acute
        "\u030f",  # double grave
        "\u032c",  # caron below
        "\u0323",  # dot below
        "\u0334",  # tilde overlay (velarized/pharyngealized)
    }
)

_BASIC_GLYPH_SUBS: tuple[tuple[str, str], ...] = (
    ("ɡ", "g"),
    ("ı", "i"),
    ("ȷ", "j"),
    ("ʦ", "ts"),
    ("ʣ", "dz"),
    ("ʧ", "tʃ"),
    ("ʤ", "dʒ"),
    ("ʨ", "tɕ"),
    ("ʥ", "dʑ"),
    ("ʈʂ", "tʂ"),
    ("ɖʐ", "dʐ"),
    ("tˡ", "tɬ"),
    ("dˡ", "dɮ"),
    ("ȵ", "ɲ"),
    ("ȶ", "c"),
    ("ȴ", "ʎ"),
    ("ɫ", "lˠ"),
    ("ʍ", "w\u0325"),
    ("cç", "c"),
    ("ɟʝ", "ɟ"),
    ("’", "ʼ"),
    ("'", "ʼ"),
    (":", "ː"),
    ("ɿ", "ɨ"),
    ("ʅ", "ɨ"),
    ("ᴀ", "a"),
    ("ᴇ", "ɛ"),
    ("ä", "a"),
    ("ñ", "ɲ"),
    ("z̥", "s"),
    ("dʱ", "d\u0324"),
    ("bʱ", "b\u0324"),
    ("gʱ", "g\u0324"),
    ("ɡʱ", "g\u0324"),
    ("gʷʱ", "g\u0324ʷ"),
    ("ɡʷʱ", "g\u0324ʷ"),
)

_PRENASAL_CLUSTERS: dict[str, str] = {
    "mb": "ᵐb",
    "mp": "ᵐp",
    "nd": "ⁿd",
    "nt": "ⁿt",
    "ndz": "ⁿdz",
    "ndʒ": "ⁿdʒ",
    "nts": "ⁿts",
    "ntʃ": "ⁿtʃ",
    "ŋg": "ᵑg",
    "ŋk": "ᵑk",
    "ŋmgb": "ŋm",
}

_NULL_TOKENS = frozenset({"∅", "Ø"})
_CREAKY_SONORANTS = frozenset({"m", "n", "ɲ", "ŋ", "l", "r", "w", "j"})
_ASCII_TO_CHAO = {"1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵"}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_compact_json(path: Path, payload: Any) -> int:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _write_pretty_json(path: Path, payload: Any) -> int:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def map_to_canonical_bipa(raw: str) -> str | None:
    """Map a raw IPA/Diachronica/PHOIBLE/Lexibank glyph onto the 737-token BIPA closure."""
    if not raw:
        return None
    s = _nfc(raw.strip())
    if not s or s in _NULL_TOKENS or s in {"-", "+", "_", "#", "<?>", "?", "∼", "*"}:
        return None
    if "|" in s:
        s = s.split("|", 1)[0].strip()
    # Skip cover classes / multi-char prose / subscripted algebraic placeholders (h2, s1, Vː)
    if re.search(r"[0-9A-Z]", s) or any(ch in s for ch in (" ", "[", "]", "(", ")", "{", "}", "/", ">", "<")):
        return None
    s = s.lstrip("*ˈˌ").rstrip("*")
    if s.startswith("ʼ"):
        # Leading apostrophe/ejective-like preglottalization on sonorants -> creaky
        rest = s[1:]
        if rest in _CREAKY_SONORANTS:
            s = rest + "\u0330"
        elif rest in {"b", "d", "g", "ɡ"}:
            s = {"b": "ɓ", "d": "ɗ", "g": "ɠ", "ɡ": "ɠ"}[rest]
        else:
            s = rest
    if not s:
        return None

    # Remove combining minus/plus below early so t̠ʃ -> tʃ and n̠d̠ʒ -> ndʒ
    s = _nfc("".join(ch for ch in unicodedata.normalize("NFD", s) if ch not in {"\u0320", "\u031f"}))
    for old, new in _BASIC_GLYPH_SUBS:
        s = s.replace(old, new)

    if s.startswith("ⁿ") and len(s) > 1:
        rest = s[1:]
        pref = "ᵐ" if rest.startswith(("p", "b", "pf", "bv")) else "ᵑ" if rest.startswith(("k", "g", "q", "ɢ")) else "ⁿ"
        s = pref + rest
    elif s in _PRENASAL_CLUSTERS:
        s = _PRENASAL_CLUSTERS[s]
    elif s in {"ˀb", "bʼ"}:
        s = "ɓ"
    elif s in {"ˀd", "dʼ"}:
        s = "ɗ"
    elif s in {"ˀg", "gʼ"}:
        s = "ɠ"

    if s.endswith("ˀ") and len(s) >= 2:
        base_ch = s[:-1]
        s = (base_ch + "\u0330") if base_ch in _CREAKY_SONORANTS else (base_ch + "ʼ")

    try:
        cand = canonicalize_bipa_token(s)
        if cand in BIPA_INVENTORY and is_valid_bipa_token(cand):
            return cand
    except (TypeError, ValueError):
        pass

    nfd = unicodedata.normalize("NFD", s)
    cleaned = _nfc("".join(ch for ch in nfd if ch not in _FALLBACK_STRIP_DIACRITICS and ch != "˞"))
    try:
        cand2 = canonicalize_bipa_token(cleaned)
        if cand2 in BIPA_INVENTORY and is_valid_bipa_token(cand2):
            return cand2
    except (TypeError, ValueError):
        pass
    return None


def _expand_inventory_table_token(raw_tok: str) -> list[str]:
    """Expand parenthesized/braced/comma/slash inventory-table tokens to canonical BIPA."""
    s = _nfc(raw_tok.strip())
    if not s:
        return []
    s = s.replace("(?)", "").replace("?", "").strip()
    # Unwrap outer (...) or {...} when matched at both ends (while preserving (x)y!)
    if len(s) >= 2 and ((s[0] == "(" and s[-1] == ")" and s.count("(") == 1 and s.count(")") == 1) or (s[0] == "{" and s[-1] == "}")):
        s = s[1:-1].strip()
    # Split comma or slash alternatives
    parts = [p.strip() for p in re.split(r"[,/]", s) if p.strip()]
    expanded_raw: list[str] = []
    for part in parts:
        # Handle optional prefix e.g. "(n)dz" -> ["dz", "ndz"]
        m = re.match(r"^\(([^()]+)\)(.+)$", part)
        if m:
            opt, base = m.group(1), m.group(2)
            expanded_raw.append(base)
            expanded_raw.append(opt + base)
        else:
            # Strip any stray unmatched parens/braces left by table extraction
            cleaned = part.strip("(){}")
            if cleaned:
                expanded_raw.append(cleaned)
    out: list[str] = []
    for cand in expanded_raw:
        bipa = map_to_canonical_bipa(cand)
        if bipa is not None and bipa not in out:
            out.append(bipa)
    return out


def _expand_bipa_pairs(raw_from: str, raw_to: str) -> list[tuple[str | None, str | None, float]]:
    """Expand pipe-separated alternations (e.g. 'k|kʷ' -> 'g|gʷ') into weighted BIPA pairs."""
    f_parts = [p.strip() for p in raw_from.split("|")] if "|" in raw_from else [raw_from.strip()]
    t_parts = [p.strip() for p in raw_to.split("|")] if "|" in raw_to else [raw_to.strip()]

    def _map_or_null(tok: str) -> tuple[bool, str | None]:
        if tok in _NULL_TOKENS:
            return True, None
        m = map_to_canonical_bipa(tok)
        return (m is not None), m

    pairs: list[tuple[str | None, str | None]] = []
    if len(f_parts) == len(t_parts):
        for fp, tp in zip(f_parts, t_parts, strict=True):
            f_ok, fm = _map_or_null(fp)
            t_ok, tm = _map_or_null(tp)
            if f_ok and t_ok and not (fm is None and tm is None):
                pairs.append((fm, tm))
    else:
        for fp in f_parts:
            f_ok, fm = _map_or_null(fp)
            if not f_ok:
                continue
            for tp in t_parts:
                t_ok, tm = _map_or_null(tp)
                if t_ok and not (fm is None and tm is None):
                    pairs.append((fm, tm))
    if not pairs:
        return []
    w = 1.0 / len(pairs)
    return [(fm, tm, w) for fm, tm in pairs]


def _normalize_chao_token(raw: str) -> str | None:
    """Convert ASCII/superscript tone numerals into canonical 1-3 digit superscript Chao tokens."""
    s = raw.strip().replace("?", "").replace("ʔ", "")
    if not s:
        return None
    if is_chao_tone_token(s):
        return s
    if all(ch in _ASCII_TO_CHAO for ch in s) and 1 <= len(s) <= 3:
        cand = "".join(_ASCII_TO_CHAO[ch] for ch in s)
        if is_chao_tone_token(cand):
            return cand
    return None


def _is_meta_appendix_cascade(cascade: Any) -> bool:
    """Return True if cascade belongs to the non-family duplicate META_APPENDIX at the back of Index Diachronica."""
    if cascade.macro_family.strip().lower() in _META_APPENDIX_HEADINGS:
        return True
    if cascade.subfamily_path and cascade.subfamily_path[0].strip().lower() in _META_APPENDIX_HEADINGS:
        return True
    return False


def _is_holdout_cascade(cascade: Any, holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec()) -> bool:
    """Return True if a real-family cascade matches any explicitly requested holdout clade."""
    if holdout_spec.is_empty:
        return False
    if cascade.macro_family.strip().lower() in holdout_spec.top_headings:
        return True
    if cascade.subfamily_path and cascade.subfamily_path[0].strip().lower() in holdout_spec.top_headings:
        return True
    blob = " / ".join([cascade.macro_family, cascade.ancestor_stage, cascade.daughter_stage, *cascade.subfamily_path])
    return bool(holdout_spec.diachronica_path_re and holdout_spec.diachronica_path_re.search(blob))


def _digamma(x: float) -> float:
    """Pure-Python digamma function psi(x) accurate to <1e-12 for x > 0."""
    res = 0.0
    while x < 8.0:
        res -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return res + math.log(x) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))


def _fit_dirichlet_multinomial_minka(count_matrix: np.ndarray, max_iter: int = 1000, tol: float = 1e-10) -> tuple[np.ndarray, int]:
    """Fit Dirichlet-Multinomial concentration vector alpha_0 via Minka's fixed-point MLE."""
    n_fam, n_cat = count_matrix.shape
    row_sums = count_matrix.sum(axis=1)
    valid_rows = row_sums > 0
    mat = count_matrix[valid_rows]
    r_sums = row_sums[valid_rows]
    probs = mat / r_sums[:, None]
    mean_p = np.maximum(probs.mean(axis=0), 1e-4)
    var_p = probs.var(axis=0)
    s_ests = [
        mean_p[k] * (1.0 - mean_p[k]) / max(float(var_p[k]), 1e-6) - 1.0
        for k in range(n_cat)
        if var_p[k] > 0
    ]
    s_init = max(1.0, float(np.median(s_ests)) if s_ests else 5.0)
    alpha = np.maximum(mean_p * s_init, 1e-3)

    iters_used = 0
    for it in range(1, max_iter + 1):
        iters_used = it
        s_sum = float(alpha.sum())
        denom = sum(_digamma(float(r_sums[m]) + s_sum) - _digamma(s_sum) for m in range(mat.shape[0]))
        if denom <= 0.0:
            break
        new_alpha = np.zeros_like(alpha)
        for k in range(n_cat):
            ak = float(alpha[k])
            num = sum(_digamma(float(mat[m, k]) + ak) - _digamma(ak) for m in range(mat.shape[0]))
            new_alpha[k] = max(1e-6, ak * num / denom)
        if float(np.max(np.abs(new_alpha - alpha))) < tol:
            alpha = new_alpha
            break
        alpha = new_alpha
    return alpha, iters_used


def _classify_conditioning_template(raw_contexts: list[str], side_conditions: list[str], cond_kind: str) -> str:
    """Map raw atomic contexts + prose_side_conditions onto canonical conditioning templates."""
    ctx_blob = " ".join(c.strip() for c in raw_contexts if c.strip())
    sc_set = set(side_conditions)
    if cond_kind == "unconditioned" and not ctx_blob and not sc_set:
        return "unconditioned"
    if "intervocalic" in sc_set or "V_V" in ctx_blob:
        return "V_V"
    if "word_final" in sc_set or "_#" in ctx_blob:
        return "_#"
    if "word_initial" in sc_set or "#_" in ctx_blob:
        return "#_"
    if "front_vowel_env" in sc_set or re.search(r"_E|_i|_e|_j", ctx_blob):
        return "_[+front]"
    if "back_vowel_env" in sc_set or re.search(r"_B|_u|_o|_w", ctx_blob):
        return "_[+back]"
    if "nasal_env" in sc_set or re.search(r"_N|N_|_m|_n|_ŋ", ctx_blob):
        return "_N"
    if "unstressed" in sc_set:
        return "unstressed"
    if "stressed" in sc_set:
        return "stressed"
    if "tonal_trigger" in sc_set:
        return "tonal_trigger"
    if "syllable_coda" in sc_set or "closed_syllable" in sc_set or "_$" in ctx_blob or "_%" in ctx_blob:
        return "coda"
    if "syllable_onset" in sc_set or "$_" in ctx_blob or "%_" in ctx_blob:
        return "onset"
    if "long_vowel" in sc_set:
        return "long_vowel"
    if "short_vowel" in sc_set:
        return "short_vowel"
    if "_V" in ctx_blob or "open_syllable" in sc_set:
        return "_V"
    if "V_" in ctx_blob:
        return "V_"
    if "_C" in ctx_blob:
        return "_C"
    if "C_" in ctx_blob:
        return "C_"
    if not ctx_blob and not sc_set:
        return "unconditioned"
    return "other_segmental"


def _normalize_counter(counts: dict[str, float], *, digits: int = 6) -> dict[str, float]:
    total = float(sum(counts.values()))
    if total <= 0.0:
        return {}
    return {k: round(float(v) / total, digits) for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))}


# ---------------------------------------------------------------------------
# Natural-Class Transition Extraction (Cover Symbols + Parallel-Series Rules)
# ---------------------------------------------------------------------------

# Ordered from most specific to most general so multi-phoneme sets resolve to
# the tightest standard natural class (e.g. {p, t, k} -> VOICELESS_STOP, not STOP/CONSONANT).
_SPECIFICITY_ORDERED_CLASSES: tuple[str, ...] = (
    "ASPIRATED",
    "EJECTIVE",
    "IMPLOSIVE",
    "CLICK",
    "VOICELESS_STOP",
    "VOICED_STOP",
    "SIBILANT",
    "AFFRICATE",
    "FRICATIVE",
    "STOP",
    "NASAL",
    "LIQUID",
    "GLIDE",
    "LARYNGEAL",
    "VOICELESS_OBSTRUENT",
    "VOICED_OBSTRUENT",
    "OBSTRUENT",
    "DORSAL",
    "CORONAL",
    "LABIAL",
    "LONG_VOWEL",
    "NASAL_VOWEL",
    "HIGH_VOWEL",
    "LOW_VOWEL",
    "MID_VOWEL",
    "ROUND_VOWEL",
    "FRONT_VOWEL",
    "BACK_VOWEL",
    "CENTRAL_VOWEL",
    "VOWEL",
    "SONORANT",
    "CONSONANT",
)

# Default Index Diachronica cover-symbol mapping aligned with global_abbreviations.json
# and STANDARD_NATURAL_CLASSES.
_GLOBAL_COVER_TO_CLASS: dict[str, str] = {
    "A": "AFFRICATE",
    "B": "BACK_VOWEL",
    "C": "CONSONANT",
    "D": "VOICED_STOP",
    "E": "FRONT_VOWEL",
    "F": "FRICATIVE",
    "G": "VOICED_STOP",
    "H": "LARYNGEAL",
    "J": "GLIDE",
    "K": "DORSAL",
    "Ḱ": "DORSAL",
    "L": "LIQUID",
    "N": "NASAL",
    "O": "OBSTRUENT",
    "P": "LABIAL",
    "Q": "DORSAL",
    "R": "SONORANT",
    "S": "STOP",
    "T": "VOICELESS_STOP",
    "V": "VOWEL",
    "W": "GLIDE",
    "Z": "FRICATIVE",
    # Common multi-letter macro series attested in Index Diachronica shards
    "TS": "SIBILANT",
    "TŠ": "AFFRICATE",
    "TŠʷ": "AFFRICATE",
    "TṢ": "AFFRICATE",
    "TŁ": "LIQUID",
    "TH": "FRICATIVE",
}


def _load_global_cover_symbols() -> dict[str, str]:
    """Load global_abbreviations.json (if present) and merge with canonical cover map."""
    mapping = dict(_GLOBAL_COVER_TO_CLASS)
    for cand in (
        SHARDS_DIR / "global_abbreviations.json",
        EXTRACTIONS_DIR / "global_abbreviations.json",
    ):
        if cand.exists():
            doc = json.loads(cand.read_text(encoding="utf-8"))
            for sym, meaning in doc.get("cover_classes", {}).items():
                if sym in mapping:
                    continue
                low = str(meaning).lower()
                if "affricate" in low:
                    mapping[sym] = "AFFRICATE"
                elif "back vowel" in low:
                    mapping[sym] = "BACK_VOWEL"
                elif "front vowel" in low:
                    mapping[sym] = "FRONT_VOWEL"
                elif "voiced plosive" in low:
                    mapping[sym] = "VOICED_STOP"
                elif "voiceless plosive" in low:
                    mapping[sym] = "VOICELESS_STOP"
                elif "plosive" in low or "stop" in low:
                    mapping[sym] = "STOP"
                elif "fricative" in low or "continuant" in low:
                    mapping[sym] = "FRICATIVE"
                elif "laryngeal" in low:
                    mapping[sym] = "LARYNGEAL"
                elif "liquid" in low:
                    mapping[sym] = "LIQUID"
                elif "nasal" in low:
                    mapping[sym] = "NASAL"
                elif "obstruent" in low:
                    mapping[sym] = "OBSTRUENT"
                elif "labial" in low:
                    mapping[sym] = "LABIAL"
                elif "velar" in low or "uvular" in low:
                    mapping[sym] = "DORSAL"
                elif "resonant" in low or "sonorant" in low:
                    mapping[sym] = "SONORANT"
                elif "approximant" in low or "semivowel" in low:
                    mapping[sym] = "GLIDE"
                elif "vowel" in low:
                    mapping[sym] = "VOWEL"
                elif "consonant" in low:
                    mapping[sym] = "CONSONANT"
            break
    return mapping


def _resolve_local_override_class(sym: str, local_overrides: dict[str, str], global_map: dict[str, str]) -> str | None:
    """Resolve a single cover symbol to a STANDARD_NATURAL_CLASSES key using local overrides first."""
    override_meaning = local_overrides.get(sym)
    if override_meaning:
        low = override_meaning.lower()
        if "click" in low:
            return "CLICK"
        if "uvular" in low or "velar" in low:
            return "DORSAL"
        if "affricate" in low:
            return "AFFRICATE"
        if "palatal" in low:
            return "CORONAL"
        if "dental" in low and "stop" in low:
            return "STOP"
        if "dental" in low:
            return "FRICATIVE"
        if "retroflex" in low:
            return "CORONAL"
        if "lateral" in low:
            return "LIQUID"
        if "open vowel" in low or "low vowel" in low:
            return "LOW_VOWEL"
        if "close" in low and "vowel" in low:
            return "HIGH_VOWEL"
        if "rounded vowel" in low:
            return "ROUND_VOWEL"
        if "vowel" in low:
            return "VOWEL"
    return global_map.get(sym)


def _strip_cover_token(raw: str) -> str:
    s = _nfc(raw.strip())
    s = s.lstrip("*ˈˌ”\"").rstrip("*")
    return s.strip()


def _refine_cover_class(cls_id: str | None, mod_feats: dict[str, str]) -> str | None:
    """Refine a base cover natural class using parsed bracket/diacritic feature modifiers."""
    if cls_id is None or not mod_feats:
        return cls_id
    if cls_id == "VOWEL":
        if mod_feats.get("long") == "+":
            cls_id = "LONG_VOWEL"
        elif mod_feats.get("nasal") == "+":
            cls_id = "NASAL_VOWEL"
    elif cls_id in {"CONSONANT", "STOP", "VOICELESS_STOP", "OBSTRUENT"}:
        if mod_feats.get("spread_glottis") == "+":
            cls_id = "ASPIRATED"
        elif mod_feats.get("constricted_glottis") == "+" and mod_feats.get("airstream") == "+":
            cls_id = "EJECTIVE"
    if cls_id == "FRICATIVE":
        if mod_feats.get("voice") == "+":
            cls_id = "VOICED_OBSTRUENT"
        elif mod_feats.get("voice") == "-":
            cls_id = "VOICELESS_OBSTRUENT"
    elif cls_id == "STOP":
        if mod_feats.get("voice") == "+":
            cls_id = "VOICED_STOP"
        elif mod_feats.get("voice") == "-":
            cls_id = "VOICELESS_STOP"
    elif cls_id == "OBSTRUENT":
        if mod_feats.get("voice") == "+":
            cls_id = "VOICED_OBSTRUENT"
        elif mod_feats.get("voice") == "-":
            cls_id = "VOICELESS_OBSTRUENT"
    return cls_id


def _parse_cover_token(
    raw: str,
    local_overrides: dict[str, str],
    global_map: dict[str, str],
) -> tuple[str | None, str, dict[str, str]]:
    """Parse a cover token (e.g. 'Vː', 'F[+voice]', 'T', 'Q') into (class_id, base_sym, mod_features)."""
    s = _strip_cover_token(raw)
    if not s or s in _NULL_TOKENS:
        return None, "", {}

    # Reject multi-segment sequences like 'iC', 'Vn', '”Vʕ', or algebraic subscripts 'C1'
    if re.search(r"\d", s):
        return None, "", {}

    mod_feats: dict[str, str] = {}
    # Extract bracketed feature annotations e.g. V[-long], F[+voice], V[+nas]
    bracket_m = re.match(r"^([^\[\]]+)\[([^\[\]]+)\]$", s)
    if bracket_m:
        base_part = bracket_m.group(1).strip()
        feat_str = bracket_m.group(2).strip().lower().replace("\u00a0", " ")
        if "tone" in feat_str:
            return None, "", {}
        for sign, key in re.findall(r"([+-])\s*([a-z]+)", feat_str):
            if key in {"long", "length"}:
                mod_feats["long"] = sign
            elif key in {"voice", "voiced"}:
                mod_feats["voice"] = sign
            elif key in {"nas", "nasal", "nasalized"}:
                mod_feats["nasal"] = sign
            elif key in {"asp", "aspirated"}:
                mod_feats["spread_glottis"] = sign
            elif key in {"cont", "continuant"}:
                mod_feats["continuant"] = sign
            elif key in {"round", "rounded", "lab", "labial"}:
                mod_feats["round"] = sign
            elif key in {"high"}:
                mod_feats["high"] = sign
            elif key in {"low"}:
                mod_feats["low"] = sign
            elif key in {"back"}:
                mod_feats["back"] = sign
            elif key in {"front"}:
                mod_feats["back"] = "-" if sign == "+" else "+"
            elif key in {"glottal", "glottalized", "ejective", "creaky"}:
                mod_feats["constricted_glottis"] = sign
                mod_feats["creaky"] = sign
            elif key in {"son", "sonorant"}:
                mod_feats["sonorant"] = sign
        s = base_part

    # Check multi-letter exact macro first (TS, TŠ, TŠʷ, TṢ, TŁ, TH)
    cls_exact = _resolve_local_override_class(s, local_overrides, global_map)
    if cls_exact is not None:
        return _refine_cover_class(cls_exact, mod_feats), s, mod_feats

    # Strip trailing diacritics/modifiers on single-letter cover symbols (Vː, Ṽ, Cʰ, Cʼ, Cʲ, Cʷ, Vˀ)
    if len(s) >= 2 and s[0] in global_map:
        base = s[0]
        tail = s[1:]
        allowed_mods = set("ːʰʷʲʼˀ\u0303\u0324\u0330\u0325")
        if all(ch in allowed_mods for ch in tail):
            cls_id = _resolve_local_override_class(base, local_overrides, global_map)
            if "ː" in tail:
                mod_feats["long"] = "+"
            if "\u0303" in tail:
                mod_feats["nasal"] = "+"
            if "ʰ" in tail:
                mod_feats["spread_glottis"] = "+"
            if "ʼ" in tail:
                mod_feats["constricted_glottis"] = "+"
                mod_feats["airstream"] = "+"
            if "ˀ" in tail:
                mod_feats["constricted_glottis"] = "+"
                mod_feats["creaky"] = "+"
            if "ʷ" in tail:
                mod_feats["round"] = "+"
            if "ʲ" in tail:
                mod_feats["high"] = "+"
                mod_feats["back"] = "-"
            if "\u0325" in tail:
                mod_feats["voice"] = "-"
            cls_id = _refine_cover_class(cls_id, mod_feats)
            return cls_id, base, mod_feats

    return None, "", {}


def _infer_cover_feature_delta(
    src_class: str,
    src_base: str,
    src_mods: dict[str, str],
    dst_class: str,
    dst_base: str,
    dst_mods: dict[str, str],
) -> dict[str, str]:
    """Infer an exact 28-feature delta for a cover-symbol -> cover-symbol shift."""
    delta: dict[str, str] = {}
    # 1. Explicit modifier changes when same base cover symbol (e.g. V -> Vː, Vː -> V, Cː -> Cʰ)
    if src_base == dst_base:
        for k, v in dst_mods.items():
            if src_mods.get(k) != v:
                delta[k] = v
        for k, v in src_mods.items():
            if k not in dst_mods and v == "+":
                delta[k] = "-"
        return {k: v for k, v in delta.items() if k in FEATURE_NAMES}

    # 2. Cross-class phonological shifts
    if src_class in {"VOICELESS_STOP", "VOICELESS_OBSTRUENT", "STOP"} and dst_class in {"VOICED_STOP", "VOICED_OBSTRUENT"}:
        delta["voice"] = "+"
    elif src_class in {"VOICED_STOP", "VOICED_OBSTRUENT", "STOP"} and dst_class in {"VOICELESS_STOP", "VOICELESS_OBSTRUENT"}:
        delta["voice"] = "-"
    elif src_class in {"STOP", "VOICELESS_STOP", "VOICED_STOP", "OBSTRUENT", "AFFRICATE", "SIBILANT"} and dst_class == "FRICATIVE":
        delta["continuant"] = "+"
        delta["delayed_release"] = "0"
    elif src_class == "FRICATIVE" and dst_class in {"STOP", "VOICELESS_STOP", "VOICED_STOP"}:
        delta["continuant"] = "-"
        delta["delayed_release"] = "-"
    elif src_class in {"STOP", "VOICELESS_STOP", "VOICED_STOP", "DORSAL", "CORONAL"} and dst_class in {"AFFRICATE", "SIBILANT"}:
        delta["delayed_release"] = "+"
        delta["strident"] = "+"
        if src_class == "DORSAL":
            delta["coronal"] = "+"
            delta["dorsal"] = "-"
    elif src_class == "DORSAL" and dst_class == "DORSAL" and src_base == "Q" and dst_base == "K":
        delta["high"] = "+"
    elif src_class == "AFFRICATE" and dst_class == "SIBILANT":
        delta["anterior"] = "+"
        delta["distributed"] = "-"
    elif src_class == "FRONT_VOWEL" and dst_class == "BACK_VOWEL":
        delta["back"] = "+"
    elif src_class == "BACK_VOWEL" and dst_class == "FRONT_VOWEL":
        delta["back"] = "-"
    elif src_class in {"STOP", "VOICED_STOP", "NASAL"} and dst_class in {"SONORANT", "LIQUID", "GLIDE"}:
        delta["sonorant"] = "+"
        delta["continuant"] = "+"
    elif src_class == "STOP" and dst_class == "NASAL":
        delta["sonorant"] = "+"
        delta["nasal"] = "+"
    elif src_class == "NASAL" and dst_class == "LARYNGEAL":
        delta["consonantal"] = "-"
        delta["sonorant"] = "-"
        delta["nasal"] = "-"

    # Apply any extra target modifiers
    for k, v in dst_mods.items():
        if k in FEATURE_NAMES:
            delta[k] = v
    return {k: v for k, v in delta.items() if k in FEATURE_NAMES}


def _tightest_natural_class(segments: list[str]) -> str | None:
    """Return the tightest STANDARD_NATURAL_CLASSES key matching all BIPA segments."""
    if not segments:
        return None
    fvs = [get_feature_vector(seg) for seg in segments if seg in BIPA_INVENTORY]
    if len(fvs) != len(segments):
        return None
    for cls_id in _SPECIFICITY_ORDERED_CLASSES:
        bundle = STANDARD_NATURAL_CLASSES[cls_id]
        if all(fv.matches(bundle) for fv in fvs):
            return cls_id
    return None


def _parse_context_classes_and_position(
    raw_contexts: list[str],
    side_conditions: list[str],
    local_overrides: dict[str, str],
    global_map: dict[str, str],
) -> tuple[str, str | None, str | None]:
    """Extract (syllable_position, left_class_id, right_class_id) on STANDARD_NATURAL_CLASSES."""
    sc_set = set(side_conditions)
    ctx_parts = [c.strip() for c in raw_contexts if c.strip()]
    ctx_blob = " ".join(ctx_parts)

    # 1. Canonical syllable_position matching ChronologicalRuleTruth.syllable_position
    if "intervocalic" in sc_set or "V_V" in ctx_blob:
        syl_pos = "intervocalic"
    elif "word_final" in sc_set or "_#" in ctx_blob:
        syl_pos = "word_final"
    elif "word_initial" in sc_set or "#_" in ctx_blob:
        syl_pos = "word_initial"
    elif "unstressed" in sc_set:
        syl_pos = "unstressed"
    elif "stressed" in sc_set:
        syl_pos = "stressed"
    elif "syllable_coda" in sc_set or "closed_syllable" in sc_set or "_$" in ctx_blob or "_%" in ctx_blob:
        syl_pos = "coda"
    elif "syllable_onset" in sc_set or "$_" in ctx_blob or "%_" in ctx_blob:
        syl_pos = "onset"
    else:
        syl_pos = "any"

    # 2. Extract left / right natural class around '_'
    left_cands: list[str] = []
    right_cands: list[str] = []

    def _side_to_class(side_tok: str) -> str | None:
        tok = side_tok.strip().strip("#$%(){}")
        if not tok:
            return None
        # If alternation e.g. i|e, try mapping all alternatives
        alts = [a.strip() for a in tok.split("|") if a.strip()]
        if len(alts) > 1:
            bipa_alts = [m for m in (map_to_canonical_bipa(a) for a in alts) if m is not None]
            if len(bipa_alts) == len(alts):
                return _tightest_natural_class(bipa_alts)
            tok = alts[0]
        # Single cover symbol
        cls_id, _, _ = _parse_cover_token(tok, local_overrides, global_map)
        if cls_id is not None:
            return cls_id
        # Single canonical BIPA segment -> tightest class
        bipa = map_to_canonical_bipa(tok)
        if bipa is not None:
            return _tightest_natural_class([bipa])
        return None

    for raw_c in ctx_parts:
        for alt_c in raw_c.split("|"):
            if "_" not in alt_c:
                continue
            left_s, right_s = alt_c.split("_", 1)
            # Immediate adjacent symbol to the left / right of '_'
            l_tok = left_s.strip()[-1:] if left_s.strip() and left_s.strip()[-1] in global_map else left_s.strip()
            r_tok = right_s.strip()[:1] if right_s.strip() and right_s.strip()[0] in global_map else right_s.strip()
            lc = _side_to_class(l_tok)
            rc = _side_to_class(r_tok)
            if lc is not None:
                left_cands.append(lc)
            if rc is not None:
                right_cands.append(rc)

    left_class_id = Counter(left_cands).most_common(1)[0][0] if left_cands else None
    right_class_id = Counter(right_cands).most_common(1)[0][0] if right_cands else None

    if syl_pos == "intervocalic":
        left_class_id = left_class_id or "VOWEL"
        right_class_id = right_class_id or "VOWEL"
    if right_class_id is None:
        if "front_vowel_env" in sc_set:
            right_class_id = "FRONT_VOWEL"
        elif "back_vowel_env" in sc_set:
            right_class_id = "BACK_VOWEL"
        elif "nasal_env" in sc_set:
            right_class_id = "NASAL"

    # Guarantee outputs are valid STANDARD_NATURAL_CLASSES keys or None
    if left_class_id not in STANDARD_NATURAL_CLASSES:
        left_class_id = None
    if right_class_id not in STANDARD_NATURAL_CLASSES:
        right_class_id = None
    return syl_pos, left_class_id, right_class_id


def _extract_natural_class_transitions(
    kept_rules: list[Any],
    kept_cascades: dict[str, Any],
    pre_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Compile cover-symbol and multi-phoneme/parallel-series rules into natural_class_transitions."""
    global_map = _load_global_cover_symbols()

    # Key: (rule_family, source_class_id, operation, delta_items, cond_type, syl_pos, left_cls, right_cls)
    agg_counts: dict[tuple[Any, ...], float] = defaultdict(float)
    agg_pairs: dict[tuple[Any, ...], Counter[tuple[str, str]]] = defaultdict(Counter)
    stats: Counter[str] = Counter()

    for r in kept_rules:
        if r.has_algebraic_placeholder:
            continue
        casc = kept_cascades[r.cascade_id]
        local_overrides = dict(casc.local_macro_overrides)
        atomics = pre_by_id[r.rule_id]["atomic_rows"]
        raw_ctxs = [a["context"] for a in atomics]
        syl_pos, left_cls, right_cls = _parse_context_classes_and_position(
            raw_ctxs, r.prose_side_conditions, local_overrides, global_map
        )
        rf_val = r.rule_family.value
        cond_type = r.conditioning_kind

        # --- Path 1: Cover-symbol rules within atomic rows ---
        cover_extracted = False
        for atomic in atomics:
            f_parts = [p.strip() for p in atomic["from"].split("|") if p.strip()]
            t_parts = [p.strip() for p in atomic["to"].split("|") if p.strip()]
            if not f_parts or not t_parts:
                continue
            # Check if any source part is a cover symbol
            parsed_f = [_parse_cover_token(fp, local_overrides, global_map) for fp in f_parts]
            valid_f = [(cid, base, mods) for cid, base, mods in parsed_f if cid is not None]
            if not valid_f:
                continue

            row_weight = 1.0 / len(valid_f)
            # Deletion: COVER > ∅
            if all(tp in _NULL_TOKENS for tp in t_parts):
                for src_cid, _, _ in valid_f:
                    if src_cid not in STANDARD_NATURAL_CLASSES:
                        continue
                    key = (rf_val, src_cid, "delete", (), cond_type, syl_pos, left_cls, right_cls)
                    agg_counts[key] += row_weight
                    cover_extracted = True
                    stats["cover_delete_rows"] += 1
                continue

            # Substitution: COVER -> COVER (with feature delta) or COVER -> canonical BIPA
            for idx_f, (src_cid, src_base, src_mods) in enumerate(valid_f):
                if src_cid not in STANDARD_NATURAL_CLASSES:
                    continue
                tp = t_parts[idx_f] if len(t_parts) == len(valid_f) else t_parts[0]
                if tp in _NULL_TOKENS:
                    key = (rf_val, src_cid, "delete", (), cond_type, syl_pos, left_cls, right_cls)
                    agg_counts[key] += row_weight
                    cover_extracted = True
                    stats["cover_delete_rows"] += 1
                    continue
                dst_cid, dst_base, dst_mods = _parse_cover_token(tp, local_overrides, global_map)
                if dst_cid is not None:
                    delta = _infer_cover_feature_delta(
                        src_cid, src_base, src_mods, dst_cid, dst_base, dst_mods
                    )
                    if delta:
                        delta_items = tuple(sorted(delta.items()))
                        key = (
                            rf_val,
                            src_cid,
                            "substitute",
                            delta_items,
                            cond_type,
                            syl_pos,
                            left_cls,
                            right_cls,
                        )
                        agg_counts[key] += row_weight
                        cover_extracted = True
                        stats["cover_substitute_rows"] += 1
                else:
                    dst_bipa = map_to_canonical_bipa(tp)
                    if dst_bipa is not None:
                        # Neutralization of a natural class to a single canonical segment (e.g. N > h, V > ə)
                        dst_fv = get_feature_vector(dst_bipa)
                        src_bundle = STANDARD_NATURAL_CLASSES[src_cid]
                        # Compute delta features where target differs from class defining bundle
                        delta = {
                            k: dst_fv[k]
                            for k, v in src_bundle.items()
                            if dst_fv[k] != v
                        }
                        # Pick up to 3 representative BIPA examples from the class
                        members = [
                            seg
                            for seg in ("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "s", "f", "x", "l", "r", "i", "e", "a", "o", "u", "ʔ", "h")
                            if seg != dst_bipa and seg in BIPA_INVENTORY and BIPA_INVENTORY[seg].matches(src_bundle)
                        ][:3]
                        if not delta and members:
                            # Use shared manner/quality delta from representative members -> dst_bipa
                            shared = {
                                f: dst_fv[f]
                                for f in ("continuant", "nasal", "lateral", "vibrant", "voice", "long", "high", "low", "back", "round")
                                if dst_fv[f] != "0" and any(get_feature_vector(m)[f] != dst_fv[f] for m in members)
                            }
                            delta = shared
                        if delta:
                            delta_items = tuple(sorted(delta.items()))
                            key = (
                                rf_val,
                                src_cid,
                                "substitute",
                                delta_items,
                                cond_type,
                                syl_pos,
                                left_cls,
                                right_cls,
                            )
                            agg_counts[key] += row_weight
                            for mem in members:
                                agg_pairs[key][(mem, dst_bipa)] += row_weight
                            cover_extracted = True
                            stats["cover_neutralization_rows"] += 1

        if cover_extracted:
            stats["cover_rules"] += 1
            stats["unique_nc_rules"] += 1
            continue

        # --- Path 2: Multi-phoneme / parallel-series BIPA rules ({p,t,k} > {b,d,g}, multi-row series) ---
        parallel_extracted = False
        sub_pairs: list[tuple[str, str]] = []
        del_segs: list[str] = []
        for atomic in atomics:
            for fm, tm, _w in _expand_bipa_pairs(atomic["from"], atomic["to"]):
                if fm is not None and tm is not None and fm != tm:
                    if (fm, tm) not in sub_pairs:
                        sub_pairs.append((fm, tm))
                elif fm is not None and tm is None:
                    if fm not in del_segs:
                        del_segs.append(fm)

        # Parallel BIPA substitution (>= 2 distinct source segments sharing a coherent feature delta)
        unique_sub_sources = {fm for fm, _ in sub_pairs}
        if len(unique_sub_sources) >= 2:
            # Group pairs by their exact per-pair feature delta (or shared core delta)
            pair_deltas: list[tuple[str, str, dict[str, str]]] = []
            for fm, tm in sub_pairs:
                fa, fb = get_feature_vector(fm), get_feature_vector(tm)
                d = {feat: fb[feat] for feat in FEATURE_NAMES if fa[feat] != fb[feat]}
                if d:
                    pair_deltas.append((fm, tm, d))
            if len(pair_deltas) >= 2:
                # Compute shared intersection of (feat, val) across all pairs first
                shared_items = set(pair_deltas[0][2].items())
                for _, _, d in pair_deltas[1:]:
                    shared_items &= set(d.items())
                coherent_pairs = [(fm, tm) for fm, tm, _ in pair_deltas]
                if not shared_items:
                    # Fallback: find largest group of >=2 pairs sharing an identical delta
                    by_delta: dict[tuple[tuple[str, str], ...], list[tuple[str, str]]] = defaultdict(list)
                    for fm, tm, d in pair_deltas:
                        by_delta[tuple(sorted(d.items()))].append((fm, tm))
                    best_delta_t, best_group = max(
                        by_delta.items(), key=lambda kv: (len({a for a, _ in kv[1]}), -len(kv[0]))
                    )
                    if len({a for a, _ in best_group}) >= 2:
                        shared_items = set(best_delta_t)
                        coherent_pairs = best_group

                if shared_items and len({a for a, _ in coherent_pairs}) >= 2:
                    src_segs = sorted({a for a, _ in coherent_pairs})
                    src_cid = _tightest_natural_class(src_segs)
                    if src_cid is not None:
                        delta_items = tuple(sorted(shared_items))
                        key = (
                            rf_val,
                            src_cid,
                            "substitute",
                            delta_items,
                            cond_type,
                            syl_pos,
                            left_cls,
                            right_cls,
                        )
                        agg_counts[key] += 1.0
                        for fm, tm in coherent_pairs:
                            agg_pairs[key][(fm, tm)] += 1.0
                        stats["parallel_bipa_sub_rules"] += 1
                        parallel_extracted = True

        # Parallel BIPA deletion (>= 2 distinct source segments deleted together)
        if len(del_segs) >= 2:
            src_cid = _tightest_natural_class(del_segs)
            if src_cid is not None:
                key = (rf_val, src_cid, "delete", (), cond_type, syl_pos, left_cls, right_cls)
                agg_counts[key] += 1.0
                stats["parallel_bipa_del_rules"] += 1
                parallel_extracted = True

        if parallel_extracted:
            stats["unique_nc_rules"] += 1

    # Filter & rank compactly so bundled JSON stays fast (<50ms) and compact (<1.2 MB)
    sorted_items = sorted(
        agg_counts.items(),
        key=lambda kv: (
            -kv[1],
            kv[0][0],
            kv[0][1],
            kv[0][2],
            kv[0][3],
            kv[0][4],
            kv[0][5],
            kv[0][6] or "",
            kv[0][7] or "",
        ),
    )
    # Keep entries with raw_count >= 1.0, capped at top 350 for size/load-time hygiene
    kept_items = [(k, cnt) for k, cnt in sorted_items if cnt >= 1.0][:350]
    total_weight = float(sum(cnt for _, cnt in kept_items)) or 1.0

    entries: list[dict[str, Any]] = []
    for key, cnt in kept_items:
        rf_val, src_cid, op, delta_items, cond_type, syl_pos, left_cls, right_cls = key
        if op == "substitute" and not delta_items:
            continue
        if op == "delete" and delta_items:
            continue
        top_pairs = [
            [fm, tm]
            for (fm, tm), _ in sorted(
                agg_pairs.get(key, Counter()).items(),
                key=lambda pv: (-pv[1], pv[0][0], pv[0][1]),
            )[:6]
        ]
        entries.append(
            {
                "rule_family": rf_val,
                "source_class_id": src_cid,
                "operation": op,
                "feature_delta": dict(delta_items),
                "sample_pairs": top_pairs,
                "conditioning_type": cond_type,
                "syllable_position": syl_pos,
                "left_class_id": left_cls,
                "right_class_id": right_cls,
                "raw_count": round(float(cnt), 4),
                "weight": round(float(cnt) / total_weight, 6),
            }
        )

    stats["compiled_entries"] = len(entries)
    stats["total_raw_patterns"] = len(agg_counts)
    return entries, dict(stats)


# ---------------------------------------------------------------------------
# Checks 1–3: Verification & De-contamination
# ---------------------------------------------------------------------------

def verify_and_load_diachronica(
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    """Run Checks 1–3 on all 41 Step B shards, preparsed_rules.json, and diachronica-data-1.csv."""
    csv_path = RAW_DIR / "diachronica" / "diachronica-data-1.csv"
    with csv_path.open(encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    if len(csv_rows) != 13244:
        raise AssertionError(f"Expected 13,244 CSV rows, found {len(csv_rows)}")

    preparsed = json.loads((SHARDS_DIR / "preparsed_rules.json").read_text(encoding="utf-8"))
    pre_rules_list = preparsed["rules"]
    pre_by_id: dict[str, dict[str, Any]] = {r["rule_id"]: r for r in pre_rules_list}
    if len(pre_by_id) != 9201:
        raise AssertionError(f"Expected 9,201 unique rule_ids in preparsed_rules.json, got {len(pre_by_id)}")

    shard_files = sorted(EXTRACTIONS_DIR.glob("shard_*_out.json"))
    if len(shard_files) != 41:
        raise AssertionError(f"Expected 41 shard extraction files, found {len(shard_files)}")

    all_cascades: dict[str, Any] = {}
    all_rules: list[Any] = []
    for sf in shard_files:
        shard_obj = ShardExtractionOutput.model_validate_json(sf.read_text(encoding="utf-8"))
        for c in shard_obj.cascades:
            if c.cascade_id in all_cascades:
                raise AssertionError(f"Duplicate cascade_id across shards: {c.cascade_id}")
            all_cascades[c.cascade_id] = c
        all_rules.extend(shard_obj.rule_annotations)

    # Check 1: Bijection & 13,244-Row Coverage
    extracted_ids = [r.rule_id for r in all_rules]
    if len(extracted_ids) != len(set(extracted_ids)):
        raise AssertionError("Duplicate rule_ids across shard_XX_out.json files")
    if set(extracted_ids) != set(pre_by_id.keys()):
        missing = sorted(set(pre_by_id.keys()) - set(extracted_ids))[:10]
        extra = sorted(set(extracted_ids) - set(pre_by_id.keys()))[:10]
        raise AssertionError(f"Bijection mismatch: missing={missing}, extra={extra}")

    seen_csv_indices: set[int] = set()
    nfc_mismatches = 0
    for rid in extracted_ids:
        for atomic in pre_by_id[rid]["atomic_rows"]:
            idx = atomic["csv_row_index"]
            seen_csv_indices.add(idx)
            csv_row = csv_rows[idx]
            # Check 2: Zero-LLM-Glyph NFC Parity
            for a_key, c_key in (("from", "From"), ("to", "To"), ("context", "Context")):
                if _nfc(atomic[a_key]) != _nfc(csv_row[c_key]):
                    nfc_mismatches += 1
                    raise AssertionError(
                        f"NFC parity mismatch at csv_row_index={idx}, rule_id={rid}, field={a_key}: "
                        f"{atomic[a_key]!r} != {csv_row[c_key]!r}"
                    )

    if seen_csv_indices != set(range(len(csv_rows))):
        raise AssertionError(
            f"Surjective CSV coverage failed: covered {len(seen_csv_indices)} / {len(csv_rows)}"
        )

    # Check 3: META_APPENDIX exclusion (always active) + optional real-clade Holdout Enforcement
    meta_appendix_cascade_ids = {cid for cid, c in all_cascades.items() if _is_meta_appendix_cascade(c)}
    holdout_cascade_ids = {
        cid
        for cid, c in all_cascades.items()
        if cid not in meta_appendix_cascade_ids and _is_holdout_cascade(c, holdout_spec)
    }
    excluded_cascade_ids = meta_appendix_cascade_ids | holdout_cascade_ids
    kept_cascade_ids = set(all_cascades.keys()) - excluded_cascade_ids
    kept_rules = [r for r in all_rules if r.cascade_id in kept_cascade_ids]

    # Assert zero META_APPENDIX or requested-holdout leaks in kept cascades
    for cid in kept_cascade_ids:
        c = all_cascades[cid]
        if _is_meta_appendix_cascade(c):
            raise AssertionError(f"META_APPENDIX leakage detected in kept cascade {cid}: {c.macro_family}")
        if _is_holdout_cascade(c, holdout_spec):
            blob = " / ".join([c.macro_family, c.ancestor_stage, c.daughter_stage, *c.subfamily_path])
            raise AssertionError(f"Holdout leakage detected in kept cascade {cid}: {blob}")

    return {
        "csv_rows": csv_rows,
        "pre_by_id": pre_by_id,
        "all_cascades": all_cascades,
        "all_rules": all_rules,
        "meta_appendix_cascade_ids": meta_appendix_cascade_ids,
        "holdout_cascade_ids": holdout_cascade_ids,
        "excluded_cascade_ids": excluded_cascade_ids,
        "kept_cascade_ids": kept_cascade_ids,
        "kept_rules": kept_rules,
        "checks": {
            "check_1_bijection_41_shards_9201_rules_13244_rows": True,
            "check_2_zero_llm_glyph_nfc_parity_mismatches": nfc_mismatches,
            "check_3_programmatic_holdout_enforcement": True,
        },
    }


# ---------------------------------------------------------------------------
# Check 4: Empirical Compilation of the 5 Prior Tables
# ---------------------------------------------------------------------------

def compile_diachronica_priors(
    verif: dict[str, Any],
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile diachronica_priors.json and diagnostics for audit_summary.json."""
    tbl_data = json.loads((SHARDS_DIR / "inventory_tables.json").read_text(encoding="utf-8"))
    tables = {t["table_id"]: t for t in tbl_data["tables"]}

    pre_by_id = verif["pre_by_id"]
    all_cascades = verif["all_cascades"]
    kept_cascade_ids = verif["kept_cascade_ids"]
    kept_rules = verif["kept_rules"]

    kept_cascades = {cid: all_cascades[cid] for cid in kept_cascade_ids}
    rules_by_cascade: dict[str, list[Any]] = defaultdict(list)
    for r in kept_rules:
        rules_by_cascade[r.cascade_id].append(r)
    for cid in rules_by_cascade:
        rules_by_cascade[cid].sort(key=lambda r: r.step_order)

    # 1. Macro-family rule-family count matrix & Minka Dirichlet MLE
    fams = [rf.value for rf in RuleFamily]
    fam_idx = {rf: idx for idx, rf in enumerate(fams)}
    macro_names = sorted({c.macro_family for c in kept_cascades.values()})
    counts_mat = np.zeros((len(macro_names), len(fams)), dtype=float)
    macro_idx = {m: i for i, m in enumerate(macro_names)}
    overall_fam_counts: Counter[str] = Counter()

    for r in kept_rules:
        m = kept_cascades[r.cascade_id].macro_family
        rf_val = r.rule_family.value
        counts_mat[macro_idx[m], fam_idx[rf_val]] += 1.0
        overall_fam_counts[rf_val] += 1

    alpha_vec, minika_iters = _fit_dirichlet_multinomial_minka(counts_mat)
    alpha_sum = float(alpha_vec.sum())
    alpha_dict = {fams[k]: round(float(alpha_vec[k]), 5) for k in range(len(fams))}
    alpha_mean_probs = {fams[k]: round(float(alpha_vec[k] / alpha_sum), 6) for k in range(len(fams))}

    # 2. Cascade step-ordering transition matrix P(family_b | family_a)
    init_counts: Counter[str] = Counter()
    step_trans: dict[str, Counter[str]] = {rf: Counter() for rf in fams}
    for cid, crules in rules_by_cascade.items():
        if not crules:
            continue
        init_counts[crules[0].rule_family.value] += 1
        for prev_r, next_r in zip(crules[:-1], crules[1:]):
            step_trans[prev_r.rule_family.value][next_r.rule_family.value] += 1

    smooth_eps = 0.5
    initial_family_probs = _normalize_counter({rf: init_counts[rf] + smooth_eps for rf in fams})
    cascade_step_matrix: dict[str, dict[str, float]] = {}
    for rf_a in fams:
        row_total = sum(step_trans[rf_a][rf_b] + smooth_eps for rf_b in fams)
        cascade_step_matrix[rf_a] = {
            rf_b: round((step_trans[rf_a][rf_b] + smooth_eps) / row_total, 6) for rf_b in fams
        }

    # 3. Conditioning distributions
    cond_kind_counts: Counter[str] = Counter()
    cond_kind_by_fam: dict[str, Counter[str]] = {rf: Counter() for rf in fams}
    side_cond_counts: Counter[str] = Counter()
    tmpl_counts: Counter[str] = Counter()
    tmpl_by_fam: dict[str, Counter[str]] = {rf: Counter() for rf in fams}

    for r in kept_rules:
        rf_val = r.rule_family.value
        cond_kind_counts[r.conditioning_kind] += 1
        cond_kind_by_fam[rf_val][r.conditioning_kind] += 1
        for sc in r.prose_side_conditions:
            side_cond_counts[sc] += 1
        raw_ctxs = [a["context"] for a in pre_by_id[r.rule_id]["atomic_rows"]]
        tmpl = _classify_conditioning_template(raw_ctxs, r.prose_side_conditions, r.conditioning_kind)
        tmpl_counts[tmpl] += 1
        tmpl_by_fam[rf_val][tmpl] += 1

    # 4. Exposure-normalized canonical BIPA segment transitions + deletions/epentheses
    exposed_cascades: Counter[str] = Counter()
    changed_bound_cascades: Counter[str] = Counter()
    changed_in_bound_inv: Counter[str] = Counter()

    trans_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    del_counts: Counter[str] = Counter()
    epenth_counts: Counter[str] = Counter()
    all_from_counts: Counter[str] = Counter()

    bound_cascade_count = 0
    for cid, casc in kept_cascades.items():
        bound_inv: set[str] = set()
        has_bound = bool(casc.bound_inventory_table_ids)
        if has_bound:
            bound_cascade_count += 1
            for tid in casc.bound_inventory_table_ids:
                for tok in tables[tid].get("phoneme_tokens", []):
                    for bipa in _expand_inventory_table_token(tok):
                        bound_inv.add(bipa)
            for seg in bound_inv:
                exposed_cascades[seg] += 1

        changed_here: set[str] = set()
        for r in rules_by_cascade.get(cid, ()):
            for atomic in pre_by_id[r.rule_id]["atomic_rows"]:
                for fm, tm, w in _expand_bipa_pairs(atomic["from"], atomic["to"]):
                    if fm is not None and tm is not None:
                        if fm != tm:
                            changed_here.add(fm)
                            trans_counts[fm][tm] += w
                            all_from_counts[fm] += w
                    elif fm is not None and tm is None:
                        changed_here.add(fm)
                        del_counts[fm] += w
                        all_from_counts[fm] += w
                    elif fm is None and tm is not None:
                        epenth_counts[tm] += w

        if has_bound:
            for seg in changed_here:
                changed_bound_cascades[seg] += 1
                if seg in bound_inv:
                    changed_in_bound_inv[seg] += 1

    # Build exposure diagnostics strictly binding changed_cascades to bound_inv (changed <= exposed)
    all_seen_segs = sorted(set(exposed_cascades) | set(changed_in_bound_inv) | set(all_from_counts))
    segment_exposure: dict[str, dict[str, Any]] = {}
    anomalies: list[dict[str, Any]] = []
    for seg in all_seen_segs:
        exp_c = int(exposed_cascades[seg])
        chg_inv = int(changed_in_bound_inv[seg])
        if chg_inv > exp_c:
            raise AssertionError(
                f"Exposure invariant violated for {seg!r}: changed_in_bound_inv={chg_inv} > exposed_cascades={exp_c}"
            )
        is_anom = chg_inv > exp_c
        if is_anom:
            anomalies.append(
                {"segment": seg, "changed_cascades": chg_inv, "exposed_cascades": exp_c}
            )
        # Empirical Bayes Beta(1, 5) smoothed per-cascade mutability when exposed; prior fallback 0.167
        smoothed_mut = (chg_inv + 1.0) / (exp_c + 6.0) if exp_c > 0 else 1.0 / 6.0
        segment_exposure[seg] = {
            "exposed_cascades": exp_c,
            "changed_cascades": chg_inv,
            "changed_in_bound_inv": chg_inv,
            "exposure_ratio": round(chg_inv / exp_c, 5) if exp_c > 0 else None,
            "anomaly_changed_gt_exposed": is_anom,
            "smoothed_mutability": round(smoothed_mut, 5),
        }

    anomalies.sort(key=lambda x: (-(x["changed_cascades"] - x["exposed_cascades"]), x["segment"]))

    # Smooth & exposure-normalize segment transitions
    # Use a pseudo-exposure denominator combining bound exposure + global empirical scale
    segment_transitions: dict[str, dict[str, dict[str, Any]]] = {}
    flat_top_transitions: list[tuple[str, str, float, float]] = []
    for fm in sorted(trans_counts):
        targets = trans_counts[fm]
        row_sum = float(sum(targets.values()))
        n_tgt = len(targets)
        # Laplace-smoothed conditional distribution P(to | from, change)
        smooth_denom = row_sum + 0.25 * n_tgt
        exp_c = exposed_cascades[fm]
        # Effective exposure scales raw counts by bound exposure when available, otherwise empirical fallback
        eff_exposure = float(exp_c + 4.0) if exp_c > 0 else float(max(12.0, row_sum * 2.0))
        seg_mut = segment_exposure[fm]["smoothed_mutability"]
        tgt_dict: dict[str, dict[str, Any]] = {}
        for tm, cnt in sorted(targets.items(), key=lambda kv: (-kv[1], kv[0])):
            cond_prob = (cnt + 0.25) / smooth_denom
            exp_norm_weight = seg_mut * cond_prob * (1.0 + math.log1p(cnt) / (1.0 + math.log1p(eff_exposure)))
            tgt_dict[tm] = {
                "raw_count": round(float(cnt), 4),
                "smoothed_prob": round(cond_prob, 6),
                "exposure_normalized_weight": round(exp_norm_weight, 6),
            }
            flat_top_transitions.append((fm, tm, float(cnt), exp_norm_weight))
        segment_transitions[fm] = tgt_dict

    flat_top_transitions.sort(key=lambda x: (-x[2], -x[3], x[0], x[1]))

    # 5. Natural-class transitions from cover-symbol & multi-phoneme parallel-series rules
    natural_class_transitions, nc_stats = _extract_natural_class_transitions(
        kept_rules=kept_rules,
        kept_cascades=kept_cascades,
        pre_by_id=pre_by_id,
    )

    meta_appendix_rules_excluded = sum(
        1 for r in verif["all_rules"] if r.cascade_id in verif["meta_appendix_cascade_ids"]
    )
    holdout_rules_excluded = sum(
        1 for r in verif["all_rules"] if r.cascade_id in verif["holdout_cascade_ids"]
    )
    source_desc = (
        "Index Diachronica (full cross-linguistic coverage; META_APPENDIX excluded; 0 held-out clades)"
        if holdout_spec.is_empty
        else (
            f"Index Diachronica (non-holdout cascades & rules; META_APPENDIX + "
            f"{len(holdout_spec.clades)} held-out clades excluded)"
        )
    )

    diachronica_payload = {
        "schema_version": "diachronica-priors-v1",
        "source": source_desc,
        "counts": {
            "total_cascades_all": len(all_cascades),
            "meta_appendix_cascades_excluded": len(verif["meta_appendix_cascade_ids"]),
            "holdout_cascades_excluded": len(verif["holdout_cascade_ids"]),
            "non_holdout_cascades": len(kept_cascades),
            "total_rules_all": len(verif["all_rules"]),
            "meta_appendix_rules_excluded": meta_appendix_rules_excluded,
            "holdout_rules_excluded": holdout_rules_excluded,
            "non_holdout_rules": len(kept_rules),
            "macro_families_count": len(macro_names),
            "bound_inventory_cascades": bound_cascade_count,
            "unique_canonical_transitions": sum(len(v) for v in segment_transitions.values()),
            "natural_class_rules_matched": int(nc_stats.get("unique_nc_rules", 0)),
            "natural_class_transition_count": len(natural_class_transitions),
            "exposure_anomaly_count": len(anomalies),
        },
        "dirichlet_rule_family": {
            "fit_method": "minka_fixed_point_mle",
            "macro_families_used": macro_names,
            "alpha_0": alpha_dict,
            "alpha_sum": round(alpha_sum, 5),
            "mean_probs": alpha_mean_probs,
            "empirical_rule_family_counts": {rf: int(overall_fam_counts[rf]) for rf in fams},
            "empirical_rule_family_probs": _normalize_counter({rf: float(overall_fam_counts[rf]) for rf in fams}),
        },
        "cascade_step_transition_matrix": {
            "initial_family_probs": initial_family_probs,
            "transitions": cascade_step_matrix,
        },
        "conditioning_kind_probs": _normalize_counter(dict(cond_kind_counts)),
        "conditioning_kind_by_family": {
            rf: _normalize_counter(dict(cond_kind_by_fam[rf])) for rf in fams
        },
        "prose_side_condition_probs": _normalize_counter(dict(side_cond_counts)),
        "conditioning_template_probs": _normalize_counter(dict(tmpl_counts)),
        "conditioning_template_by_family": {
            rf: _normalize_counter(dict(tmpl_by_fam[rf])) for rf in fams
        },
        "segment_exposure": segment_exposure,
        "exposure_anomalies": anomalies,
        "segment_transitions": segment_transitions,
        "natural_class_transitions": natural_class_transitions,
        "deletion_segments": {
            seg: {"raw_count": round(float(cnt), 4), "prob": round(float(cnt) / sum(del_counts.values()), 6)}
            for seg, cnt in del_counts.most_common()
        },
        "epenthesis_segments": {
            seg: {"raw_count": round(float(cnt), 4), "prob": round(float(cnt) / sum(epenth_counts.values()), 6)}
            for seg, cnt in epenth_counts.most_common()
        },
    }

    diagnostics = {
        "minka_iterations": minika_iters,
        "natural_class_extraction_stats": nc_stats,
        "top_30_bipa_transitions": [
            {
                "from_bipa": fm,
                "to_bipa": tm,
                "raw_count": round(cnt, 4),
                "exposure_normalized_weight": round(wt, 6),
                "exposed_cascades": segment_exposure[fm]["exposed_cascades"],
                "changed_cascades": segment_exposure[fm]["changed_cascades"],
            }
            for fm, tm, cnt, wt in flat_top_transitions[:30]
        ],
    }
    return diachronica_payload, diagnostics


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
    """Return True if Glottocode descends from any explicitly requested holdout clade."""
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


def _is_holdout_language(
    gcode: str,
    tree: dict[str, tuple[str, str]],
    *labels: str,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> bool:
    """Combined Glottolog-tree + clade-keyword holdout check for PHOIBLE/BDPROTO/tono_db."""
    if holdout_spec.is_empty:
        return False
    if gcode and _is_glottolog_holdout(gcode, tree, holdout_spec):
        return True
    blob = " ".join(x for x in labels if x)
    return bool(holdout_spec.lang_keyword_re and holdout_spec.lang_keyword_re.search(blob))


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


def _classify_inventory_series(seg: str, p_row: dict[str, str] | None) -> set[str]:
    """Classify a PHOIBLE/BDPROTO segment into consonant/vowel/tone and typological series."""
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
        return tags

    bipa = map_to_canonical_bipa(seg)
    if bipa is not None and BIPA_INVENTORY[bipa]["syllabic"] == "+":
        tags.add("class:vowel")
        if BIPA_INVENTORY[bipa]["nasal"] == "+":
            tags.add("nasal_vowel")
        if BIPA_INVENTORY[bipa]["long"] == "+":
            tags.add("long_vowel")
        if BIPA_INVENTORY[bipa]["back"] == "-" and BIPA_INVENTORY[bipa]["round"] == "+":
            tags.add("front_rounded_vowel")
    elif any(c in seg for c in "aeiouyøɛœɔɑɒʌɤɯɨʉɪʊəɐɜɞæ"):
        tags.add("class:vowel")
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


def _map_inventory_anchors(items: list[dict[str, Any]], *, want_vowel: bool) -> dict[str, dict[str, Any]]:
    """Map raw BDPROTO/PHOIBLE segment anchors cleanly onto canonical BIPA segments."""
    merged: dict[str, dict[str, Any]] = {}
    for item in items:
        bipa = map_to_canonical_bipa(item["segment"])
        if bipa is None:
            continue
        is_v = BIPA_INVENTORY[bipa]["syllabic"] == "+"
        if is_v != want_vowel:
            continue
        cnt = int(item["inventory_count"])
        rate = float(item["rate"])
        if bipa not in merged:
            merged[bipa] = {"inventory_count": cnt, "rate": round(min(1.0, rate), 4)}
        else:
            merged[bipa]["inventory_count"] = max(merged[bipa]["inventory_count"], cnt)
            merged[bipa]["rate"] = round(min(1.0, max(merged[bipa]["rate"], rate)), 4)
    return dict(sorted(merged.items(), key=lambda kv: (-kv[1]["rate"], kv[0])))


def compile_inventory_priors(
    glottolog_tree: dict[str, tuple[str, str]],
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    """Compile inventory_priors.json directly from BDPROTO + PHOIBLE 2.0 (optionally holdout-filtered)."""
    phoible_params: dict[str, dict[str, str]] = {}
    phoible_feats_by_seg: dict[str, dict[str, str]] = {}
    with (RAW_DIR / "phoible" / "parameters.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["ID"].strip()
            seg = _nfc(row["Name"].strip())
            phoible_params[pid] = row
            if seg not in phoible_feats_by_seg:
                phoible_feats_by_seg[seg] = row

    # 1. BDPROTO (filtered via Glottolog tree + keywords, InventoryType == 'all')
    bd_invs: dict[str, dict[str, Any]] = {}
    with (RAW_DIR / "bdproto" / "bdproto.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            bid = row["BdprotoID"].strip()
            phon = _nfc(row.get("Phoneme", "").strip())
            if not bid or not phon or phon == "NA":
                continue
            if bid not in bd_invs:
                lname = row.get("LanguageName", "").strip()
                lfam = row.get("LanguageFamily", "").strip()
                lroot = row.get("LanguageFamilyRoot", "").strip()
                gc = row.get("Glottocode", "").strip()
                bd_invs[bid] = {
                    "inventory_type": row.get("InventoryType", "").strip().lower(),
                    "in_holdout_clade": _is_holdout_language(
                        gc, glottolog_tree, lname, lroot, lfam, holdout_spec=holdout_spec
                    ),
                    "phonemes": [],
                }
            bd_invs[bid]["phonemes"].append(phon)

    bd_kept = [
        r for r in bd_invs.values()
        if not r["in_holdout_clade"] and r["inventory_type"] == "all"
    ]
    bd_tot, bd_cs, bd_vs, bd_ts = [], [], [], []
    bd_series: Counter[str] = Counter()
    bd_c_freq: Counter[str] = Counter()
    bd_v_freq: Counter[str] = Counter()
    for rec in bd_kept:
        segs = list(dict.fromkeys(rec["phonemes"]))
        c_cnt = v_cnt = t_cnt = 0
        inv_tags: set[str] = set()
        for seg in segs:
            tags = _classify_inventory_series(seg, phoible_feats_by_seg.get(seg))
            inv_tags.update(tags)
            if "class:tone" in tags:
                t_cnt += 1
            elif "class:vowel" in tags:
                v_cnt += 1
                bd_v_freq[seg] += 1
            else:
                c_cnt += 1
                bd_c_freq[seg] += 1
        bd_tot.append(c_cnt + v_cnt + t_cnt)
        bd_cs.append(c_cnt)
        bd_vs.append(v_cnt)
        bd_ts.append(t_cnt)
        for tag in inv_tags:
            if not tag.startswith("class:"):
                bd_series[tag] += 1

    n_bd = max(len(bd_kept), 1)
    bd_summary = {
        "inventory_count": len(bd_kept),
        "total_size": _quantiles(bd_tot),
        "consonant_count": _quantiles(bd_cs),
        "vowel_count": _quantiles(bd_vs),
        "tone_count": _quantiles(bd_ts),
        "series_prevalence": {
            k: {"count": v, "rate": round(v / n_bd, 4)} for k, v in bd_series.most_common()
        },
        "top_consonants": [
            {"segment": k, "inventory_count": v, "rate": round(v / n_bd, 4)}
            for k, v in bd_c_freq.most_common(150)
        ],
        "top_vowels": [
            {"segment": k, "inventory_count": v, "rate": round(v / n_bd, 4)}
            for k, v in bd_v_freq.most_common(80)
        ],
    }

    # 2. PHOIBLE 2.0 (filtered via Glottolog tree + keywords)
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
            ph_inv_lang[iid] = row["Language_ID"].strip()
            ph_inv_segs[iid].append((_nfc(row["Value"].strip()), row["Parameter_ID"].strip()))

    ph_all_ids = sorted(ph_inv_segs.keys(), key=lambda x: int(x) if x.isdigit() else 0)
    ph_kept_ids: list[str] = []
    for iid in ph_all_ids:
        lang = ph_langs.get(ph_inv_lang[iid], {})
        if not _is_holdout_language(
            lang.get("Glottocode", ""),
            glottolog_tree,
            lang.get("Name", ""),
            lang.get("Family_Name", ""),
            holdout_spec=holdout_spec,
        ):
            ph_kept_ids.append(iid)

    ph_tot, ph_cs, ph_vs, ph_ts, ph_cv = [], [], [], [], []
    ph_series: Counter[str] = Counter()
    ph_c_freq: Counter[str] = Counter()
    ph_v_freq: Counter[str] = Counter()
    for iid in ph_kept_ids:
        meta = ph_invs_meta.get(iid, {})
        c_cnt = int(meta["count_consonants"]) if meta.get("count_consonants", "").isdigit() else 0
        v_cnt = int(meta["count_vowels"]) if meta.get("count_vowels", "").isdigit() else 0
        t_cnt = int(meta["count_tones"]) if meta.get("count_tones", "").isdigit() else 0
        tot_cnt = int(meta["count_phonemes"]) if meta.get("count_phonemes", "").isdigit() else (c_cnt + v_cnt + t_cnt)
        ph_tot.append(tot_cnt)
        ph_cs.append(c_cnt)
        ph_vs.append(v_cnt)
        ph_ts.append(t_cnt)
        if v_cnt > 0:
            ph_cv.append(c_cnt / v_cnt)
        inv_tags: set[str] = set()
        seen_c: set[str] = set()
        seen_v: set[str] = set()
        for seg, pid in ph_inv_segs[iid]:
            tags = _classify_inventory_series(seg, phoible_params.get(pid))
            inv_tags.update(tags)
            if "class:consonant" in tags and seg not in seen_c:
                seen_c.add(seg)
                ph_c_freq[seg] += 1
            elif "class:vowel" in tags and seg not in seen_v:
                seen_v.add(seg)
                ph_v_freq[seg] += 1
        for tag in inv_tags:
            if not tag.startswith("class:"):
                ph_series[tag] += 1

    n_ph = max(len(ph_kept_ids), 1)
    ph_summary = {
        "inventory_count": len(ph_kept_ids),
        "total_size": _quantiles(ph_tot),
        "consonant_count": _quantiles(ph_cs),
        "vowel_count": _quantiles(ph_vs),
        "tone_count": _quantiles(ph_ts),
        "cv_ratio": _quantiles(ph_cv),
        "series_prevalence": {
            k: {"count": v, "rate": round(v / n_ph, 4)} for k, v in ph_series.most_common()
        },
        "top_consonants": [
            {"segment": k, "inventory_count": v, "rate": round(v / n_ph, 4)}
            for k, v in ph_c_freq.most_common(150)
        ],
        "top_vowels": [
            {"segment": k, "inventory_count": v, "rate": round(v / n_ph, 4)}
            for k, v in ph_v_freq.most_common(80)
        ],
    }

    bd_c = _map_inventory_anchors(bd_summary["top_consonants"], want_vowel=False)
    bd_v = _map_inventory_anchors(bd_summary["top_vowels"], want_vowel=True)
    ph_c = _map_inventory_anchors(ph_summary["top_consonants"], want_vowel=False)
    ph_v = _map_inventory_anchors(ph_summary["top_vowels"], want_vowel=True)

    # Blended root-inventory anchor rates (60% BDPROTO proto-inventories, 40% PHOIBLE dispersion)
    blended_c = {
        seg: round(0.6 * bd_c.get(seg, {}).get("rate", 0.0) + 0.4 * ph_c.get(seg, {}).get("rate", 0.0), 5)
        for seg in sorted(set(bd_c) | set(ph_c))
    }
    blended_v = {
        seg: round(0.6 * bd_v.get(seg, {}).get("rate", 0.0) + 0.4 * ph_v.get(seg, {}).get("rate", 0.0), 5)
        for seg in sorted(set(bd_v) | set(ph_v))
    }

    inv_scope = "full cross-linguistic" if holdout_spec.is_empty else "non-holdout"
    return {
        "schema_version": "inventory-priors-v1",
        "sources": [
            f"BDPROTO {inv_scope} proto-inventories (n={bd_summary['inventory_count']})",
            f"PHOIBLE 2.0 {inv_scope} inventories (n={ph_summary['inventory_count']})",
        ],
        "bdproto": {
            "inventory_count": bd_summary["inventory_count"],
            "total_size": bd_summary["total_size"],
            "consonant_count": bd_summary["consonant_count"],
            "vowel_count": bd_summary["vowel_count"],
            "tone_count": bd_summary["tone_count"],
            "series_prevalence": bd_summary["series_prevalence"],
            "core_consonant_anchors": bd_c,
            "core_vowel_anchors": bd_v,
        },
        "phoible": {
            "inventory_count": ph_summary["inventory_count"],
            "total_size": ph_summary["total_size"],
            "consonant_count": ph_summary["consonant_count"],
            "vowel_count": ph_summary["vowel_count"],
            "tone_count": ph_summary["tone_count"],
            "cv_ratio": ph_summary["cv_ratio"],
            "series_prevalence": ph_summary["series_prevalence"],
            "core_consonant_anchors": ph_c,
            "core_vowel_anchors": ph_v,
        },
        "blended_anchor_weights": {
            "consonants": dict(sorted(blended_c.items(), key=lambda kv: (-kv[1], kv[0]))),
            "vowels": dict(sorted(blended_v.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
    }


def _map_positional_bipa(items: list[dict[str, Any]]) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for item in items:
        bipa = map_to_canonical_bipa(item["segment"])
        if bipa is not None:
            counts[bipa] += int(item["count"])
    return _normalize_counter(dict(counts))


def _derive_omnc_weights(morpheme_skeletons: list[dict[str, Any]]) -> dict[str, float]:
    """Derive syllable Onset / Medial / Nucleus / Coda structural weights from morpheme CV skeletons."""
    # Parse each morpheme skeleton into syllable chunks around V nuclei
    syll_total = 0.0
    onset_present = 0.0
    complex_onset = 0.0
    medial_present = 0.0
    coda_present = 0.0
    complex_coda = 0.0
    open_syll = 0.0
    vowel_only_syll = 0.0

    for item in morpheme_skeletons:
        skel = item["skeleton"]
        w = float(item["prob"])
        # Maximal-onset syllabification across CV skeletons (keeps initial CCV intact)
        sylls = re.split(
            r"(?<=V)(?=CV)|(?<=VC)(?=CV)|(?<=VCC)(?=CV)|(?<=VCCC)(?=CV)",
            skel,
        )
        for s in sylls:
            m = re.match(r"^(C*)(V+)(C*)$", s)
            if not m:
                continue
            ons, nuc, cod = m.groups()
            syll_total += w
            if len(ons) >= 1:
                onset_present += w
            if len(ons) >= 2:
                complex_onset += w
                medial_present += w
            if len(cod) >= 1:
                coda_present += w
            else:
                open_syll += w
            if len(cod) >= 2:
                complex_coda += w
            if len(ons) == 0 and len(cod) == 0:
                vowel_only_syll += w

    if syll_total <= 0.0:
        return {}
    return {
        "onset_rate": round(onset_present / syll_total, 5),
        "complex_onset_rate": round(complex_onset / syll_total, 5),
        "medial_glide_slot_rate": round(medial_present / syll_total, 5),
        "nucleus_rate": 1.0,
        "coda_rate": round(coda_present / syll_total, 5),
        "complex_coda_rate": round(complex_coda / syll_total, 5),
        "open_syllable_rate": round(open_syll / syll_total, 5),
        "bare_vowel_syllable_rate": round(vowel_only_syll / syll_total, 5),
    }


def _renormalize_template_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Renormalize retained CV template probabilities so they sum strictly to 1.0."""
    if not entries:
        return []
    weights = [float(x.get("count", x.get("prob", 0.0))) for x in entries]
    total = sum(weights)
    if total <= 0.0:
        return []
    out = [
        {"skeleton": str(x["skeleton"]), "prob": round(w / total, 6)}
        for x, w in zip(entries, weights, strict=True)
    ]
    drift = round(1.0 - sum(item["prob"] for item in out), 6)
    if abs(drift) > 0.0:
        out[0]["prob"] = round(out[0]["prob"] + drift, 6)
    return out


def _aggregate_within_doc_pairs(
    ctx_doc_counts: dict[int, Counter[tuple[int, int]]],
    doc_set: set[int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[tuple[int, int], float],
    dict[tuple[int, int], float],
    np.ndarray,
    np.ndarray,
]:
    """Compute doculect-equally-weighted ``O_w`` and within-doculect ``E_within``."""
    o_w: dict[tuple[int, int], float] = defaultdict(float)
    e_w: dict[tuple[int, int], float] = defaultdict(float)
    m1_w: dict[int, float] = defaultdict(float)
    m2_w: dict[int, float] = defaultdict(float)
    for did in doc_set:
        cnts = ctx_doc_counts.get(did)
        if not cnts:
            continue
        nd = sum(cnts.values())
        if nd <= 0:
            continue
        inv = 1.0 / float(nd)
        dm1: dict[int, float] = defaultdict(float)
        dm2: dict[int, float] = defaultdict(float)
        for (a, b), c in cnts.items():
            p = c * inv
            o_w[(a, b)] += p
            dm1[a] += p
            dm2[b] += p
        for a, pa in dm1.items():
            m1_w[a] += pa
        for b, pb in dm2.items():
            m2_w[b] += pb
        for a, pa in dm1.items():
            for b, pb in dm2.items():
                e_w[(a, b)] += pa * pb
    keys = sorted(set(o_w.keys()) | set(e_w.keys()))
    xs = np.array([k[0] for k in keys], dtype=np.int32)
    ys = np.array([k[1] for k in keys], dtype=np.int32)
    ov = np.array([o_w.get(k, 0.0) for k in keys], dtype=np.float64)
    ev = np.array([e_w.get(k, 0.0) for k in keys], dtype=np.float64)
    m1_arr = np.zeros(max(m1_w.keys(), default=0) + 1, dtype=np.float64)
    m2_arr = np.zeros(max(m2_w.keys(), default=0) + 1, dtype=np.float64)
    for k, v in m1_w.items():
        m1_arr[k] = v
    for k, v in m2_w.items():
        m2_arr[k] = v
    return xs, ys, ov, ev, o_w, e_w, m1_arr, m2_arr


def _score_model_batch(
    ctx: str,
    model: dict[str, Any],
    phi: np.ndarray,
    props: dict[str, Any],
    xs: np.ndarray,
    ys: np.ndarray,
    psi: np.ndarray | None = None,
) -> np.ndarray:
    s = (
        np.einsum("ij,ij->i", phi[xs] @ model["W"], phi[ys])
        + phi[ys] @ model["u"]
        + phi[xs] @ model["v"]
        + model["b"]
    )
    if model["w_psi"] is not None:
        if psi is None:
            psi = compute_psi_batch(ctx, xs, ys, props)
        s = s + psi @ model["w_psi"]
    return s


def _quantiles_summary(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def _compile_phonotactic_v2_model_and_envelopes() -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Fit pure-NumPy Model B + Model C (< 80 KB), stratified donor envelopes, and Lexibank baselines."""
    corpus_npz_path = EXTRACTED_DIR / "lexibank_phonotactics_v2_corpus.npz"
    meta_json_path = EXTRACTED_DIR / "lexibank_phonotactics_v2_meta.json"
    if not corpus_npz_path.is_file() or not meta_json_path.is_file():
        raise FileNotFoundError(
            "Missing lexibank_phonotactics_v2_corpus.npz / meta.json; run "
            "scripts/priors/extract_lexibank_and_open_priors.py first."
        )

    data = np.load(corpus_npz_path)
    toks_l = data["toks"].tolist()
    offsets_l = data["offsets"].tolist()
    doc_ids_l = data["doc_ids"].tolist()
    has_morph_l = data["has_morph"].tolist()
    is_v_l = data["is_vowel"].tolist()
    meta = json.loads(meta_json_path.read_text(encoding="utf-8"))
    sym_list: list[str] = meta["sym_list"]
    sym_to_id = {s: i for i, s in enumerate(sym_list)}
    doculect_meta: list[dict[str, Any]] = meta["doculect_meta"]
    n_docs = len(doculect_meta)

    phi = build_phi_matrix(sym_list)
    props = compute_symbol_props(sym_list)
    artifact_id_pairs: set[tuple[int, int]] = {
        (sym_to_id[a], sym_to_id[b])
        for a, b in SPLIT_ONSET_DIGRAPH_ARTIFACTS
        if a in sym_to_id and b in sym_to_id
    }

    ctx_doc_counts: dict[str, dict[int, Counter[tuple[int, int]]]] = {
        c: defaultdict(Counter) for c in PHONOTACTIC_CONTEXTS
    }
    c1vc2_mono_counts: dict[int, Counter[tuple[int, int]]] = defaultdict(Counter)
    v1v2_mono_counts: dict[int, Counter[tuple[int, int]]] = defaultdict(Counter)
    doc_run_lens: dict[str, list[Counter[int]]] = {
        p: [Counter() for _ in range(n_docs)] for p in ("onset", "medial", "coda")
    }
    doc_word_indices: list[list[int]] = [[] for _ in range(n_docs)]

    # Per-doculect accumulators for donor envelopes & Lexibank realism baselines
    doc_cv_templates: list[Counter[str]] = [Counter() for _ in range(n_docs)]
    doc_onset_class_words: list[Counter[str]] = [Counter() for _ in range(n_docs)]
    doc_coda_single_counts: list[Counter[str]] = [Counter() for _ in range(n_docs)]
    doc_coda_cc_class_words: list[Counter[str]] = [Counter() for _ in range(n_docs)]
    doc_nc_tot = np.zeros(n_docs, dtype=np.int32)
    doc_nc_het = np.zeros(n_docs, dtype=np.int32)
    doc_oo_tot = np.zeros(n_docs, dtype=np.int32)
    doc_oo_clash = np.zeros(n_docs, dtype=np.int32)
    doc_onset_cc_words = np.zeros(n_docs, dtype=np.int32)
    doc_onset_cc_fall_eq = np.zeros(n_docs, dtype=np.int32)
    doc_onset_ccc_words = np.zeros(n_docs, dtype=np.int32)
    doc_medial_cc_words = np.zeros(n_docs, dtype=np.int32)
    doc_coda_cc_words = np.zeros(n_docs, dtype=np.int32)
    doc_coda_cc_rising = np.zeros(n_docs, dtype=np.int32)
    doc_coda_ccc_words = np.zeros(n_docs, dtype=np.int32)
    doc_word_len_sum = np.zeros(n_docs, dtype=np.int64)
    doc_v_words = np.zeros(n_docs, dtype=np.int32)

    place_arr = props["place"]
    manner_arr = props["manner"]
    son_arr = props["son"]
    voice_arr = props["voice"]
    back_arr = props["back"]
    rnd_arr = props["rnd"]

    # Position-split CCC triples per doculect (for onset_ccc / medial_ccc / coda_ccc fitting)
    doc_ccc_triples: dict[str, dict[int, list[tuple[int, int, int]]]] = {
        p: defaultdict(list) for p in ("onset", "medial", "coda")
    }

    for wi in range(len(doc_ids_l)):
        a = offsets_l[wi]
        b = offsets_l[wi + 1]
        d = doc_ids_l[wi]
        hm = has_morph_l[wi]
        L = b - a
        doc_word_indices[d].append(wi)
        doc_word_len_sum[d] += L

        first_v = -1
        last_v = -1
        for k in range(a, b):
            if is_v_l[toks_l[k]]:
                if first_v == -1:
                    first_v = k
                last_v = k

        if first_v == -1:
            continue
        doc_v_words[d] += 1

        # Collapse split prenasalized / voiceless-nasal onset digraph artifacts (#mb/#nd/#ŋg/#hm/#hn)
        onset_start = a
        ol_raw = first_v - a
        collapsed_artifact = False
        if ol_raw >= 2 and (toks_l[a], toks_l[a + 1]) in artifact_id_pairs:
            collapsed_artifact = True
            ol = ol_raw - 1
            onset_start = a + 1
        else:
            ol = ol_raw

        doc_run_lens["onset"][d][ol] += 1
        if ol >= 2:
            doc_onset_cc_words[d] += 1
            x0, y0 = toks_l[onset_start], toks_l[onset_start + 1]
            ctx_doc_counts["onset_CC"][d][(x0, y0)] += 1
            doc_onset_class_words[d][classify_onset_cc(x0, y0, props)] += 1
            if son_arr[x0] >= son_arr[y0]:
                doc_onset_cc_fall_eq[d] += 1
            if ol >= 3:
                doc_onset_ccc_words[d] += 1
                for j in range(onset_start, first_v - 2):
                    doc_ccc_triples["onset"][d].append((toks_l[j], toks_l[j + 1], toks_l[j + 2]))

        cl = b - (last_v + 1)
        doc_run_lens["coda"][d][cl] += 1
        if cl == 1:
            c_fin = toks_l[b - 1]
            m_fin = manner_arr[c_fin]
            if m_fin == "N":
                doc_coda_single_counts[d]["N"] += 1
            elif m_fin == "P" and voice_arr[c_fin] == -1:
                doc_coda_single_counts[d]["vless_P"] += 1
            elif m_fin == "H":
                doc_coda_single_counts[d]["H"] += 1
            elif m_fin in ("L", "G"):
                doc_coda_single_counts[d]["LG"] += 1
            else:
                doc_coda_single_counts[d]["other_obs"] += 1
        elif cl >= 2:
            doc_coda_cc_words[d] += 1
            xc, yc = toks_l[b - 2], toks_l[b - 1]
            ctx_doc_counts["coda_CC"][d][(xc, yc)] += 1
            doc_coda_cc_class_words[d][classify_coda_cc(xc, yc, props)] += 1
            if son_arr[xc] < son_arr[yc]:
                doc_coda_cc_rising[d] += 1
            if cl >= 3:
                doc_coda_ccc_words[d] += 1
                for j in range(last_v + 1, b - 2):
                    doc_ccc_triples["coda"][d].append((toks_l[j], toks_l[j + 1], toks_l[j + 2]))

        # Build artifact-collapsed CV skeleton for donor template distribution
        skel_start = onset_start if collapsed_artifact else a
        skel_str = "".join("V" if is_v_l[toks_l[k]] else "C" for k in range(skel_start, b))
        if len(skel_str) <= 10:
            doc_cv_templates[d][skel_str] += 1

        # Medial C runs between first_v and last_v
        has_med_cc = False
        rs = -1
        for k in range(first_v + 1, last_v + 1):
            if not is_v_l[toks_l[k]]:
                if rs == -1:
                    rs = k
            elif rs != -1:
                ml = k - rs
                doc_run_lens["medial"][d][ml] += 1
                if ml >= 2:
                    has_med_cc = True
                    cm = ctx_doc_counts["medial_CC"][d]
                    for j in range(rs, k - 1):
                        cm[(toks_l[j], toks_l[j + 1])] += 1
                    if ml >= 3:
                        for j in range(rs, k - 2):
                            doc_ccc_triples["medial"][d].append((toks_l[j], toks_l[j + 1], toks_l[j + 2]))
                rs = -1
        if has_med_cc:
            doc_medial_cc_words[d] += 1

        # Adjacent CV, VC, VV + NC / voicing-clash counters (skip collapsed onset artifact boundary)
        for k in range(skel_start, b - 1):
            x, y = toks_l[k], toks_l[k + 1]
            vx, vy = is_v_l[x], is_v_l[y]
            if (not vx) and vy:
                ctx_doc_counts["CV"][d][(x, y)] += 1
            elif vx and (not vy):
                ctx_doc_counts["VC"][d][(x, y)] += 1
            elif vx and vy:
                ctx_doc_counts["VV"][d][(x, y)] += 1
            else:
                mx, my = manner_arr[x], manner_arr[y]
                if mx == "N" and my in ("P", "F", "A"):
                    doc_nc_tot[d] += 1
                    px, py = place_arr[x], place_arr[y]
                    if px in ("LAB", "COR", "DOR") and py in ("LAB", "COR", "DOR") and px != py:
                        doc_nc_het[d] += 1
                elif mx in ("P", "F", "A") and my in ("P", "F", "A"):
                    doc_oo_tot[d] += 1
                    if voice_arr[x] != voice_arr[y]:
                        doc_oo_clash[d] += 1

        # Non-adjacent monomorphemic C1VC2 & V1...V2
        if not hm:
            c1m = c1vc2_mono_counts[d]
            for k in range(skel_start, b - 2):
                x, mid, y = toks_l[k], toks_l[k + 1], toks_l[k + 2]
                if (not is_v_l[x]) and is_v_l[mid] and (not is_v_l[y]):
                    c1m[(x, y)] += 1
            v1m = v1v2_mono_counts[d]
            prev_v = -1
            prev_v_idx = -1
            for k in range(first_v, last_v + 1):
                s = toks_l[k]
                if is_v_l[s]:
                    if prev_v != -1 and k - prev_v_idx >= 2:
                        v1m[(prev_v, s)] += 1
                    prev_v = s
                    prev_v_idx = k

    # Deterministic 85/15 family split for kappa tuning (using all extracted doculects)
    rng_split = np.random.default_rng(20261224)
    fam_to_docs: dict[str, list[int]] = defaultdict(list)
    for m in doculect_meta:
        fam_to_docs[m["family_root"]].append(m["doc_id"])
    all_doc_ids = set(range(n_docs))
    fam_keys = sorted(fam_to_docs.keys())
    rng_split.shuffle(fam_keys)
    val_target = int(0.15 * n_docs)
    val_docs: set[int] = set()
    fit_docs: set[int] = set()
    for fk in fam_keys:
        ds = fam_to_docs[fk]
        if len(val_docs) + len(ds) <= val_target * 1.05:
            val_docs.update(ds)
        else:
            fit_docs.update(ds)

    # Fit Model B + Model C (keeping compact size < 80 KB!)
    contexts_payload: dict[str, Any] = {}
    slot_marginals: dict[str, dict[str, float]] = {}

    for ctx in PHONOTACTIC_CONTEXTS:
        f_xs, f_ys, f_ow, f_ew, _, _, _, _ = _aggregate_within_doc_pairs(ctx_doc_counts[ctx], fit_docs)
        f_psi = compute_psi_batch(ctx, f_xs, f_ys, props)
        m_fit = fit_bilinear_maxent(phi, f_xs, f_ys, f_ow, f_ew, psi=f_psi, l2_w=10.0, l2_uv=2.0, l2_psi=5.0)
        s_fit = _score_model_batch(ctx, m_fit, phi, props, f_xs, f_ys, psi=f_psi)
        f_lookup = {
            (int(f_xs[i]), int(f_ys[i])): (float(f_ow[i]), float(f_ew[i]))
            for i in range(len(f_xs))
        }

        v_xs, v_ys, v_ow, v_ew, _, _, _, _ = _aggregate_within_doc_pairs(ctx_doc_counts[ctx], val_docs)
        v_psi = compute_psi_batch(ctx, v_xs, v_ys, props)
        v_sb = _score_model_batch(ctx, m_fit, phi, props, v_xs, v_ys, psi=v_psi)

        best_kappa = 8.0
        best_ll = -1e18
        for kappa in (1.0, 2.0, 4.0, 8.0, 16.0):
            lk = math.log(kappa)
            s_val = np.empty_like(v_sb)
            for i in range(len(v_xs)):
                key = (int(v_xs[i]), int(v_ys[i]))
                sb = float(v_sb[i])
                if key in f_lookup:
                    fo, fe = f_lookup[key]
                    num = float(np.logaddexp(math.log(fo), lk + sb)) if fo > 0.0 else (lk + sb)
                    s_val[i] = num - math.log(fe + kappa)
                else:
                    s_val[i] = sb
            ll = float(np.sum(v_ow * s_val - (v_ow + v_ew) * np.logaddexp(0.0, s_val)))
            if ll > best_ll:
                best_ll = ll
                best_kappa = kappa

        # Refit Model B + Model C on full doculect set
        xs, ys, ow, ew, _, _, m1_arr, m2_arr = _aggregate_within_doc_pairs(ctx_doc_counts[ctx], all_doc_ids)
        psi = compute_psi_batch(ctx, xs, ys, props)
        m_full = fit_bilinear_maxent(phi, xs, ys, ow, ew, psi=psi, l2_w=10.0, l2_uv=2.0, l2_psi=5.0)

        # Enforce explicit directional blind-spot ceilings so sparse slot-marginal PMI
        # (e.g. Bantu syllabic m- prefixes or Slavic #rC / -Cn#) never rewards illegal
        # sonority reversals in onset_CC or obstruent/affricate-to-sonorant in coda_CC.
        if m_full["w_psi"] is not None and ctx in ("onset_CC", "coda_CC"):
            rel_idx = {nm: i for i, nm in enumerate(rel_names_for_ctx(ctx))}
            w_psi_adj = m_full["w_psi"].copy()
            if ctx == "onset_CC":
                for feat_nm, cap in (
                    ("liq_to_obs", -1.25),
                    ("nas_to_obs", -1.10),
                    ("nas_nas", -0.95),
                    ("son_reversal", -0.45),
                ):
                    idx_f = rel_idx[feat_nm]
                    w_psi_adj[idx_f] = min(float(w_psi_adj[idx_f]), cap)
            elif ctx == "coda_CC":
                for feat_nm, cap in (
                    ("obs_or_aff_to_son", -1.05),
                    ("aff_to_son", -0.85),
                    ("son_delta_pos", -0.45),
                ):
                    idx_f = rel_idx[feat_nm]
                    w_psi_adj[idx_f] = min(float(w_psi_adj[idx_f]), cap)
            m_full["w_psi"] = w_psi_adj

        s_full = _score_model_batch(ctx, m_full, phi, props, xs, ys, psi=psi)

        # Save positional slot marginals for onset_CC (#C1, #C2) and coda_CC (C1#, C2#)
        if ctx == "onset_CC":
            slot_marginals["onset_c1"] = _normalize_counter(
                {sym_list[i]: float(m1_arr[i]) for i in range(len(m1_arr)) if m1_arr[i] > 0.0},
                digits=5,
            )
            slot_marginals["onset_c2"] = _normalize_counter(
                {sym_list[i]: float(m2_arr[i]) for i in range(len(m2_arr)) if m2_arr[i] > 0.0},
                digits=5,
            )
        elif ctx == "coda_CC":
            slot_marginals["coda_c1"] = _normalize_counter(
                {sym_list[i]: float(m1_arr[i]) for i in range(len(m1_arr)) if m1_arr[i] > 0.0},
                digits=5,
            )
            slot_marginals["coda_c2"] = _normalize_counter(
                {sym_list[i]: float(m2_arr[i]) for i in range(len(m2_arr)) if m2_arr[i] > 0.0},
                digits=5,
            )

        # Compact sparse Model C residual overrides keeping total Model B+C < 80 KB
        lk_best = math.log(best_kappa)
        raw_overrides: list[tuple[float, str, float]] = []
        for i in range(len(xs)):
            xi = int(xs[i])
            yi = int(ys[i])
            fo = float(ow[i])
            fe = float(ew[i])
            sb = float(s_full[i])
            num = float(np.logaddexp(math.log(fo), lk_best + sb)) if fo > 0.0 else (lk_best + sb)
            delta = (num - math.log(fe + best_kappa)) - sb
            # Never override upward on onset sonority reversals (nasal/liquid + obs, nas+nas)
            # or coda obstruent/affricate + sonorant pairs.
            if delta > 0.0:
                if ctx == "onset_CC" and (
                    (manner_arr[xi] in ("L", "N") and manner_arr[yi] in ("P", "F", "A"))
                    or (manner_arr[xi] == "N" and manner_arr[yi] == "N")
                ):
                    continue
                if ctx == "coda_CC" and (
                    manner_arr[xi] in ("P", "F", "A") and manner_arr[yi] in ("N", "L", "G")
                ):
                    continue
            if abs(delta) >= 0.22 and (fo >= 0.6 or fe >= 1.2):
                importance = abs(delta) * (fo + fe)
                raw_overrides.append((importance, f"{sym_list[xi]}\t{sym_list[yi]}", round(delta, 3)))
        raw_overrides.sort(reverse=True)
        # Keep top 220 overrides per CC context and top 120 for CV/VC/VV (~1000 overrides total)
        cap_ov = 220 if ctx.endswith("_CC") else 120
        pair_overrides = {k: v for _, k, v in sorted(raw_overrides[:cap_ov], key=lambda item: item[1])}

        contexts_payload[ctx] = {
            "W": [[round(float(val), 4) for val in row] for row in m_full["W"]],
            "u": [round(float(val), 4) for val in m_full["u"]],
            "v": [round(float(val), 4) for val in m_full["v"]],
            "b": round(float(m_full["b"]), 4),
            "rel_names": list(rel_names_for_ctx(ctx)),
            "w_psi": [round(float(val), 4) for val in m_full["w_psi"]],
            "kappa": best_kappa,
            "pair_overrides": pair_overrides,
        }

    # Position-split CCC contour weights (onset / medial / coda separately!)
    ccc_shape_weights: dict[str, dict[str, float]] = {}
    ccc_rng = np.random.default_rng(20261225)
    for pos_name in ("onset", "medial", "coda"):
        xp_list: list[np.ndarray] = []
        wp_list: list[float] = []
        xn_list: list[np.ndarray] = []
        wn_list: list[float] = []
        for d, triples in doc_ccc_triples[pos_name].items():
            if not triples:
                continue
            wis = doc_word_indices[d]
            c_pool = [toks_l[k] for wi in wis for k in range(offsets_l[wi], offsets_l[wi + 1]) if not is_v_l[toks_l[k]]]
            if not c_pool:
                continue
            wd = 1.0 / float(len(triples))
            for tr in triples:
                xp_list.append(compute_ccc_features(tr, props))
                wp_list.append(wd)
                fake = (
                    c_pool[int(ccc_rng.integers(len(c_pool)))],
                    c_pool[int(ccc_rng.integers(len(c_pool)))],
                    c_pool[int(ccc_rng.integers(len(c_pool)))],
                )
                xn_list.append(compute_ccc_features(fake, props))
                wn_list.append(wd)
        if xp_list:
            x_ccc = np.vstack([np.asarray(xp_list), np.asarray(xn_list)])
            y_ccc = np.concatenate([np.ones(len(xp_list)), np.zeros(len(xn_list))])
            w_ccc = np.concatenate([np.asarray(wp_list), np.asarray(wn_list)])
            def _ccc_fg(theta: np.ndarray, Xm=x_ccc, ym=y_ccc, wm=w_ccc) -> tuple[float, np.ndarray]:
                s = Xm @ theta
                loss = float(np.sum(wm * (np.logaddexp(0.0, s) - ym * s))) + 0.5 * 2.0 * float(np.sum(theta * theta))
                sig = 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))
                grad = Xm.T @ (wm * (sig - ym)) + 2.0 * theta
                return loss, grad
            w_fit = lbfgs_minimize(_ccc_fg, np.zeros(len(CCC_FEAT_NAMES), dtype=np.float64), maxiter=80)
            # Enforce peripheral non-sibilant trough penalty safety floor (onset/coda cannot reward #hmn/-sdzn#)
            if pos_name in ("onset", "coda"):
                w_fit[1] = min(float(w_fit[1]), -0.85)  # non_s_trough
                w_fit[3] = min(float(w_fit[3]), -0.45)  # has_laryngeal
                w_fit[4] = min(float(w_fit[4]), -0.60)  # two_nas_or_aff
                w_fit[5] = min(float(w_fit[5]), -0.50)  # has_voice_clash
            ccc_shape_weights[pos_name] = {
                nm: round(float(w_fit[i]), 4) for i, nm in enumerate(CCC_FEAT_NAMES)
            }
        else:
            ccc_shape_weights[pos_name] = {nm: 0.0 for nm in CCC_FEAT_NAMES}

    # Global monomorphemic non-adjacent C1VC2 OCP-Place and V1...V2 harmony log-O/E
    _, _, _, _, c1_ow, c1_ew, _, _ = _aggregate_within_doc_pairs(c1vc2_mono_counts, all_doc_ids)
    _, _, _, _, v1_ow, v1_ew, _, _ = _aggregate_within_doc_pairs(v1v2_mono_counts, all_doc_ids)

    def _agg_log_oe(ow_map: dict[tuple[int, int], float], ew_map: dict[tuple[int, int], float], pred_fn: Any) -> float:
        os_v = 0.0
        es_v = 0.0
        for key in set(ow_map.keys()) | set(ew_map.keys()):
            if pred_fn(key[0], key[1]):
                os_v += ow_map.get(key, 0.0)
                es_v += ew_map.get(key, 0.0)
        if os_v > 0.0 and es_v > 0.0:
            return round(float(math.log(os_v / es_v)), 4)
        return 0.0

    nonlocal_weights = {
        "c1vc2_same_place_nonid": _agg_log_oe(
            c1_ow,
            c1_ew,
            lambda a, b: a != b and place_arr[a] in ("LAB", "COR", "DOR") and place_arr[a] == place_arr[b],
        ),
        "c1vc2_identical": _agg_log_oe(c1_ow, c1_ew, lambda a, b: a == b),
        "v1v2_same_back": _agg_log_oe(
            v1_ow, v1_ew, lambda a, b: back_arr[a] in (-1, 1) and back_arr[a] == back_arr[b]
        ),
        "v1v2_same_round": _agg_log_oe(
            v1_ow, v1_ew, lambda a, b: a != b and rnd_arr[a] == rnd_arr[b]
        ),
        "v1v2_identical": _agg_log_oe(v1_ow, v1_ew, lambda a, b: a == b),
    }

    phonotactic_model = {
        "version": 2,
        "feature_names": list(FEATURE_NAMES),
        "s_min": -4.0,
        "s_max": 2.8,
        "alias_recovery": meta.get("alias_recovery", {}),
        "slot_marginals": slot_marginals,
        "nonlocal_weights": nonlocal_weights,
        "ccc_shape_weights": ccc_shape_weights,
        "contexts": contexts_payload,
    }

    # --- Compile Stratified Empirical Donor-Doculect Structural Envelopes (~280-360 doculects) ---
    # Strictly exclude benchmark evaluation families (Indo-European / Polynesian / Burmish / Lolo-Burmese)
    # and require >= 200 strict-BIPA-aliased vowel-containing words.
    candidate_donors_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Also accumulate Lexibank leaf-realism reference baselines across all >= 200-word doculects
    base_onset_cc: list[float] = []
    base_medial_cc: list[float] = []
    base_coda_cc: list[float] = []
    base_onset_ccc: list[float] = []
    base_coda_ccc: list[float] = []
    base_fall_eq_onset: list[float] = []
    base_rising_coda: list[float] = []
    base_het_nc: list[float] = []
    base_voice_clash: list[float] = []
    base_mean_len: list[float] = []
    base_max_onset_hist: Counter[int] = Counter()
    base_max_coda_hist: Counter[int] = Counter()

    for d, dm in enumerate(doculect_meta):
        nw = int(doc_v_words[d])
        if nw < 200:
            continue

        # Quantile-clean (>= 2% word-share cutoff) max_onset, max_medial, max_coda!
        def _cleaned_max(run_counter: Counter[int], lo: int, hi: int) -> int:
            best = lo
            for k in range(lo, hi + 1):
                cnt_ge_k = sum(v for rl, v in run_counter.items() if rl >= k)
                if (cnt_ge_k / float(nw)) >= 0.02:
                    best = k
            return best

        max_ons = _cleaned_max(doc_run_lens["onset"][d], 1, 3)
        max_cod = _cleaned_max(doc_run_lens["coda"][d], 0, 3)
        max_med = _cleaned_max(doc_run_lens["medial"][d], 1, max(1, max_ons + max_cod))

        ons_cc_r = float(doc_onset_cc_words[d]) / float(nw)
        med_cc_r = float(doc_medial_cc_words[d]) / float(nw)
        cod_cc_r = float(doc_coda_cc_words[d]) / float(nw)
        ons_ccc_r = float(doc_onset_ccc_words[d]) / float(nw)
        cod_ccc_r = float(doc_coda_ccc_words[d]) / float(nw)
        het_nc_r = float(doc_nc_het[d]) / float(doc_nc_tot[d]) if doc_nc_tot[d] >= 5 else 0.25
        vc_r = float(doc_oo_clash[d]) / float(doc_oo_tot[d]) if doc_oo_tot[d] >= 5 else 0.15

        base_onset_cc.append(ons_cc_r)
        base_medial_cc.append(med_cc_r)
        base_coda_cc.append(cod_cc_r)
        base_onset_ccc.append(ons_ccc_r)
        base_coda_ccc.append(cod_ccc_r)
        if doc_onset_cc_words[d] >= 5:
            base_fall_eq_onset.append(float(doc_onset_cc_fall_eq[d]) / float(doc_onset_cc_words[d]))
        if doc_coda_cc_words[d] >= 5:
            base_rising_coda.append(float(doc_coda_cc_rising[d]) / float(doc_coda_cc_words[d]))
        if doc_nc_tot[d] >= 5:
            base_het_nc.append(het_nc_r)
        if doc_oo_tot[d] >= 5:
            base_voice_clash.append(vc_r)
        base_mean_len.append(float(doc_word_len_sum[d]) / float(nw))
        base_max_onset_hist[max_ons] += 1
        base_max_coda_hist[max_cod] += 1

        # Exclude benchmark evaluation clades / datasets from donor envelopes!
        if dm.get("is_benchmark_holdout", False):
            continue

        # Licensed onset cluster classes (>= 2% word share OR >= 15% of onset-CC words when max_onset >= 2)
        lic_onset: list[str] = []
        if max_ons >= 2:
            oc_tot = max(1, int(doc_onset_cc_words[d]))
            for cls_nm in ("obstruent_liquid", "obstruent_glide", "sibilant_stop", "other_rising_cc", "other_cc"):
                cnt_cls = int(doc_onset_class_words[d].get(cls_nm, 0))
                if (cnt_cls / float(nw)) >= 0.02 or (cls_nm != "other_cc" and (cnt_cls / float(oc_tot)) >= 0.15):
                    lic_onset.append(cls_nm)
            if not lic_onset:
                lic_onset.append("obstruent_liquid")

        # Licensed coda classes
        lic_coda: list[str] = []
        if max_cod == 0:
            lic_coda.append("open_only")
        else:
            cs = doc_coda_single_counts[d]
            cs_tot = max(1, sum(cs.values()))
            f_nas = cs.get("N", 0) / float(cs_tot)
            f_vp = (cs.get("vless_P", 0) + cs.get("H", 0)) / float(cs_tot)
            f_lg = cs.get("LG", 0) / float(cs_tot)
            f_oth = cs.get("other_obs", 0) / float(cs_tot)
            if f_nas >= 0.85:
                lic_coda.append("nasal_only")
            elif (f_nas + f_vp) >= 0.85 and f_oth < 0.08:
                lic_coda.append("nasal_or_voiceless_stop")
            elif (f_nas + f_lg) >= 0.85 and f_oth < 0.08:
                lic_coda.append("sonorant_only")
            else:
                lic_coda.append("single_c")
            if max_cod >= 2:
                cc_tot = max(1, int(doc_coda_cc_words[d]))
                if (doc_coda_cc_class_words[d].get("falling_cc", 0) / float(cc_tot)) >= 0.15:
                    lic_coda.append("falling_cc")
                if (doc_coda_cc_class_words[d].get("sibilant_appendix_cc", 0) / float(cc_tot)) >= 0.15:
                    lic_coda.append("sibilant_appendix_cc")
                if "falling_cc" not in lic_coda and "sibilant_appendix_cc" not in lic_coda:
                    lic_coda.append("falling_cc")

        # Quantile-cleaned CV template probs matching (max_ons, max_med, max_cod)
        from conlang_cognate_generation.phonology.syllable import (
            SyllabificationGrammar,
            is_skeleton_licit_for_grammar,
        )
        d_gram = SyllabificationGrammar(max_onset=max_ons, max_coda=max_cod)
        valid_skels = [
            (sk, cnt)
            for sk, cnt in doc_cv_templates[d].most_common(40)
            if "V" in sk
            and 2 <= len(sk) <= 8
            and (cnt / float(nw)) >= 0.01
            and is_skeleton_licit_for_grammar(sk, d_gram)
        ][:16]
        if not valid_skels:
            valid_skels = [
                (sk, cnt)
                for sk, cnt in doc_cv_templates[d].most_common(12)
                if "V" in sk and 2 <= len(sk) <= 8 and is_skeleton_licit_for_grammar(sk, d_gram)
            ]
        if not valid_skels:
            continue
        sk_tot = float(sum(c for _, c in valid_skels))
        cv_probs = {sk: round(c / sk_tot, 4) for sk, c in valid_skels}
        # Re-normalize drift
        sk_first = valid_skels[0][0]
        cv_probs[sk_first] = round(cv_probs[sk_first] + (1.0 - sum(cv_probs.values())), 4)

        # Empirical per-doculect OCP-Place & Vowel Harmony weights (EB-shrunk toward global mean)
        c1_d = c1vc2_mono_counts.get(d)
        ocp_w = 0.65
        if c1_d and sum(c1_d.values()) >= 20:
            tot_c1 = float(sum(c1_d.values()))
            m1_c = defaultdict(float)
            m2_c = defaultdict(float)
            obs_sp = 0.0
            for (x, y), c in c1_d.items():
                m1_c[x] += c / tot_c1
                m2_c[y] += c / tot_c1
                if x != y and place_arr[x] in ("LAB", "COR", "DOR") and place_arr[x] == place_arr[y]:
                    obs_sp += c / tot_c1
            exp_sp = sum(
                pa * pb
                for x, pa in m1_c.items()
                for y, pb in m2_c.items()
                if x != y and place_arr[x] in ("LAB", "COR", "DOR") and place_arr[x] == place_arr[y]
            )
            if exp_sp > 0.01:
                emp_ratio = (obs_sp * tot_c1 + 8.0 * 0.72 * exp_sp) / (exp_sp * tot_c1 + 8.0 * exp_sp)
                ocp_w = float(np.clip(-math.log(max(emp_ratio, 0.25)) / 0.35, 0.15, 1.5))

        v1_d = v1v2_mono_counts.get(d)
        vh_w = 0.50
        if v1_d and sum(v1_d.values()) >= 20:
            tot_v1 = float(sum(v1_d.values()))
            m1_v = defaultdict(float)
            m2_v = defaultdict(float)
            obs_sb = 0.0
            for (x, y), c in v1_d.items():
                m1_v[x] += c / tot_v1
                m2_v[y] += c / tot_v1
                if back_arr[x] in (-1, 1) and back_arr[x] == back_arr[y]:
                    obs_sb += c / tot_v1
            exp_sb = sum(
                pa * pb
                for x, pa in m1_v.items()
                for y, pb in m2_v.items()
                if back_arr[x] in (-1, 1) and back_arr[x] == back_arr[y]
            )
            if exp_sb > 0.01:
                emp_vr = (obs_sb * tot_v1 + 8.0 * 1.15 * exp_sb) / (exp_sb * tot_v1 + 8.0 * exp_sb)
                vh_w = float(np.clip(math.log(max(emp_vr, 0.85)) / 0.25, 0.10, 1.5))

        donor_rec = {
            "donor_id": f"{dm['dataset']}:{dm['lang_id']}",
            "family_root": dm["family_root"],
            "n_words": nw,
            "max_onset": max_ons,
            "max_medial": max_med,
            "max_coda": max_cod,
            "cv_template_probs": cv_probs,
            "licensed_onset_classes": lic_onset,
            "licensed_coda_classes": lic_coda,
            "ocp_place_weight": round(ocp_w, 3),
            "vowel_harmony_weight": round(vh_w, 3),
            "heterorganic_nc_rate": round(het_nc_r, 4),
            "voicing_clash_rate": round(vc_r, 4),
            "onset_cc_rate": round(ons_cc_r, 4),
            "coda_cc_rate": round(cod_cc_r, 4),
        }
        candidate_donors_by_fam[dm["family_root"]].append(donor_rec)

    # Stratify ~300 donor envelopes across Glottolog root families (balanced across typologies)
    # Sort each family's doculects deterministically by (structural variety, -n_words, donor_id)
    selected_donors: list[dict[str, Any]] = []
    fams_sorted = sorted(candidate_donors_by_fam.keys())
    fam_queues: dict[str, list[dict[str, Any]]] = {}
    for fk in fams_sorted:
        recs = sorted(
            candidate_donors_by_fam[fk],
            key=lambda r: (-int(r["n_words"]), r["donor_id"]),
        )
        # Prioritize distinct (max_onset, max_coda, coda_class) within each family first!
        seen_sig: set[tuple[int, int, str]] = set()
        diverse_first: list[dict[str, Any]] = []
        rest: list[dict[str, Any]] = []
        for r in recs:
            sig = (r["max_onset"], r["max_coda"], r["licensed_coda_classes"][0])
            if sig not in seen_sig:
                seen_sig.add(sig)
                diverse_first.append(r)
            else:
                rest.append(r)
        fam_queues[fk] = diverse_first + rest

    # Round-robin stratified selection across all non-benchmark Glottolog root families up to 320 envelopes
    target_donors = 320
    round_idx = 0
    while len(selected_donors) < target_donors:
        added_this_round = False
        for fk in fams_sorted:
            q = fam_queues[fk]
            if round_idx < len(q):
                selected_donors.append(q[round_idx])
                added_this_round = True
                if len(selected_donors) >= target_donors:
                    break
        if not added_this_round:
            break
        round_idx += 1

    selected_donors.sort(key=lambda r: (r["family_root"], r["donor_id"]))

    realism_baselines = {
        "min_words_per_doculect": 200,
        "doculect_count": len(base_onset_cc),
        "excluded_benchmark_clades_from_donors": list(LEGACY_HELD_OUT_DIACHRONICA_CLADES),
        "excluded_benchmark_datasets_from_donors": list(LEGACY_HELD_OUT_DATASETS),
        "donor_envelope_count": len(selected_donors),
        "donor_family_root_count": len({r["family_root"] for r in selected_donors}),
        "onset_cc_rate": _quantiles_summary(base_onset_cc),
        "medial_cc_rate": _quantiles_summary(base_medial_cc),
        "coda_cc_rate": _quantiles_summary(base_coda_cc),
        "onset_ccc_rate": _quantiles_summary(base_onset_ccc),
        "coda_ccc_rate": _quantiles_summary(base_coda_ccc),
        "falling_or_equal_onset_cc_rate": _quantiles_summary(base_fall_eq_onset),
        "rising_coda_cc_rate": _quantiles_summary(base_rising_coda),
        "heterorganic_nc_rate": _quantiles_summary(base_het_nc),
        "obstruent_voicing_clash_rate": _quantiles_summary(base_voice_clash),
        "mean_word_cv_length": _quantiles_summary(base_mean_len),
        "max_onset_dist": _normalize_counter({str(k): float(v) for k, v in base_max_onset_hist.items()}, digits=4),
        "max_coda_dist": _normalize_counter({str(k): float(v) for k, v in base_max_coda_hist.items()}, digits=4),
    }

    return phonotactic_model, selected_donors, realism_baselines


def compile_phonotactic_priors(
    holdout_datasets: tuple[str, ...] = DEFAULT_HELD_OUT_DATASETS,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    """Compile phonotactic_priors.json (v2) from extracted Lexibank phonotactics."""
    raw = json.loads((EXTRACTED_DIR / "lexibank_phonotactics.json").read_text(encoding="utf-8"))
    st = raw["stats"]
    pos = raw["positional_bipa_frequencies"]
    syn = raw["synonymy_and_cognate_rates"]

    tone_counts: Counter[str] = Counter()
    for item in pos["top_tones"]:
        chao = _normalize_chao_token(item["segment"])
        if chao is not None:
            tone_counts[chao] += int(item["count"])

    word_cv_hist = {
        k: float(v)
        for k, v in raw["word_cv_length_dist"]["histogram"].items()
        if int(k) >= 1 and float(v) > 0.0
    }
    word_cv_templates = _renormalize_template_entries(raw["top_word_cv_skeletons"])
    morpheme_cv_templates = _renormalize_template_entries(raw["top_morpheme_cv_skeletons"])

    is_full = (
        not holdout_datasets
        and holdout_spec.is_empty
        and st.get("filtered_holdout_clade_forms", 0) == 0
        and len(st.get("holdout_datasets", [])) == 0
    )
    lex_source = (
        f"Lexibank full cross-linguistic ({st['datasets_with_segments']} segmented datasets, "
        f"{st['clean_segmented_forms']} clean forms; 0 holdout-clade forms excluded)"
        if is_full
        else (
            f"Lexibank Glottolog-filtered non-holdout ({st['datasets_with_segments']} segmented datasets, "
            f"{st['clean_segmented_forms']} clean forms; "
            f"{st.get('filtered_holdout_clade_forms', 0)} holdout-clade forms excluded)"
        )
    )

    phonotactic_model, donor_envelopes, realism_baselines = _compile_phonotactic_v2_model_and_envelopes()

    return {
        "schema_version": "phonotactic-priors-v2",
        "source": lex_source,
        "dataset_count": st["datasets_with_segments"],
        "clean_segmented_forms": st["clean_segmented_forms"],
        "tone_form_rate": raw["tone_form_rate"],
        "polymorphemic_form_rate": raw["polymorphemic_form_rate"],
        "synonymy_rate": syn["synonymy_rate"],
        "split_cognate_rate": syn["split_cognate_rate"],
        "cross_concept_cognate_rate": syn["cross_concept_cognate_rate"],
        "forms_per_cell_probs": _normalize_counter(
            {k: float(v) for k, v in syn["forms_per_cell_histogram"].items()}
        ),
        "word_segment_length": {
            "summary": raw["word_segment_length_dist"]["summary"],
            "probs": _normalize_counter({k: float(v) for k, v in raw["word_segment_length_dist"]["histogram"].items()}),
        },
        "word_cv_length": {
            "summary": raw["word_cv_length_dist"]["summary"],
            "probs": _normalize_counter(word_cv_hist),
        },
        "morpheme_count": {
            "summary": raw["morpheme_count_dist"]["summary"],
            "probs": _normalize_counter({k: float(v) for k, v in raw["morpheme_count_dist"]["histogram"].items()}),
        },
        "morpheme_cv_length": {
            "summary": raw["morpheme_cv_length_dist"]["summary"],
            "probs": _normalize_counter({k: float(v) for k, v in raw["morpheme_cv_length_dist"]["histogram"].items()}),
        },
        "word_cv_templates": word_cv_templates,
        "morpheme_cv_templates": morpheme_cv_templates,
        "syllable_slot_weights": _derive_omnc_weights(morpheme_cv_templates),
        "positional_bipa_weights": {
            "consonants": _map_positional_bipa(pos["top_consonants"]),
            "vowels": _map_positional_bipa(pos["top_vowels"]),
            "initial": _map_positional_bipa(pos["top_initial"]),
            "medial": _map_positional_bipa(pos["top_medial"]),
            "final": _map_positional_bipa(pos["top_final"]),
            "tones": _normalize_counter(dict(tone_counts)),
        },
        "phonotactic_model": phonotactic_model,
        "donor_envelopes": donor_envelopes,
        "lexibank_realism_baselines": realism_baselines,
    }


def _map_pos_enum(raw_pos: str) -> str:
    low = raw_pos.strip().lower()
    if low == "verb":
        return PartOfSpeech.VERB.value
    if low == "adjective":
        return PartOfSpeech.ADJECTIVE.value
    if "function" in low or "closed" in low:
        return PartOfSpeech.FUNCTION.value
    return PartOfSpeech.NOUN.value


def compile_concept_priors(
    holdout_datasets: tuple[str, ...] = DEFAULT_HELD_OUT_DATASETS,
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    """Compile concept_priors.json from extracted WOLD, Lexibank cognacy turnover, and CLICS3."""
    raw = json.loads((EXTRACTED_DIR / "concept_and_colex_priors.json").read_text(encoding="utf-8"))
    clics = raw["clics3_summary"]

    # Map concepticon_id -> semantic_cluster_id from Glottolog-filtered CLICS3 modularity clusters
    concepticon_to_cluster: dict[str, int] = {}
    compact_clusters: list[dict[str, Any]] = []
    for cl in clics["clusters"]:
        cid_num = int(cl["cluster_id"])
        for cid in cl["concepticon_ids"]:
            if cid and cid not in concepticon_to_cluster:
                concepticon_to_cluster[cid] = cid_num
        compact_clusters.append(
            {
                "cluster_id": cid_num,
                "size": int(cl["size"]),
                "dominant_category": cl["dominant_category"],
                "sample_glosses": cl["sample_glosses"][:6],
            }
        )

    cluster_adjacency: dict[str, dict[str, float]] = clics["cluster_adjacency"]

    # Compute POS-level non-holdout WOLD means for fallback on concepts unattested in the 32 kept languages
    pos_b_vals: dict[str, list[float]] = defaultdict(list)
    pos_a_vals: dict[str, list[float]] = defaultdict(list)
    all_b_vals: list[float] = []
    all_a_vals: list[float] = []
    for c in raw["concepts"]:
        pos_enum = _map_pos_enum(c.get("pos_class", "Noun"))
        if c.get("wold_borrowed_score") is not None:
            val_b = float(c["wold_borrowed_score"])
            pos_b_vals[pos_enum].append(val_b)
            all_b_vals.append(val_b)
        if c.get("wold_age_score") is not None:
            val_a = float(c["wold_age_score"])
            pos_a_vals[pos_enum].append(val_a)
            all_a_vals.append(val_a)

    global_b_mean = float(np.mean(all_b_vals)) if all_b_vals else 0.25
    global_a_mean = float(np.mean(all_a_vals)) if all_a_vals else 0.80
    pos_default_b = {
        pos_k: (float(np.mean(vals)) if vals else global_b_mean)
        for pos_k, vals in pos_b_vals.items()
    }
    pos_default_a = {
        pos_k: (float(np.mean(vals)) if vals else global_a_mean)
        for pos_k, vals in pos_a_vals.items()
    }

    # Compute stability_gamma (relative lexical replacement hazard multiplier, mean == 1.0)
    # strictly from non-holdout WOLD age/borrowability and non-holdout Lexibank cognacy turnover
    # (zero IE-only Pagel-2007 or unfiltered worldwide aggregate tables).
    raw_gammas: list[float] = []
    temp_concepts: list[dict[str, Any]] = []
    for c in raw["concepts"]:
        pos_enum = _map_pos_enum(c.get("pos_class", "Noun"))
        raw_borrow = c.get("wold_borrowed_score")
        wold_borrow = float(raw_borrow) if raw_borrow is not None else pos_default_b.get(pos_enum, global_b_mean)
        raw_age = c.get("wold_age_score")
        wold_age = float(raw_age) if raw_age is not None else pos_default_a.get(pos_enum, global_a_mean)
        lex_turnover = c.get("lexibank_relative_turnover")

        # Relative hazard factors centered near 1.0 (higher = faster replacement; lower = ultra-stable core)
        age_factor = max(0.18, (1.06 - wold_age) / 0.28)
        factors: list[float] = [age_factor]
        if lex_turnover is not None:
            factors.append(max(0.15, float(lex_turnover)))
        gamma_raw = float(np.mean(factors))
        raw_gammas.append(gamma_raw)

        cid_str = str(c.get("concepticon_id") or "")
        sem_cluster = concepticon_to_cluster.get(cid_str, -1)
        temp_concepts.append(
            {
                "wold_id": c["wold_id"],
                "concepticon_id": cid_str,
                "gloss": c["gloss"],
                "pos_class": pos_enum,
                "core_list": bool(c.get("core_list", False)),
                "stability_gamma": gamma_raw,
                "borrowability_b": round(min(1.0, max(0.0, wold_borrow)), 5),
                "semantic_cluster_id": sem_cluster,
            }
        )

    mean_gamma = float(np.mean(raw_gammas)) if raw_gammas else 1.0
    for item in temp_concepts:
        item["stability_gamma"] = round(item["stability_gamma"] / mean_gamma, 5)

    # Compute POS class distributions directly from the final 1,814 temp_concepts
    pos_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in temp_concepts:
        pos_groups[item["pos_class"]].append(item)
    total_concepts = max(len(temp_concepts), 1)
    pos_class_distributions: dict[str, dict[str, float | int]] = {}
    for pos_key in sorted(pos_groups):
        grp = pos_groups[pos_key]
        pos_class_distributions[pos_key] = {
            "count": len(grp),
            "proportion": round(len(grp) / total_concepts, 6),
            "borrowability_mean": round(float(np.mean([x["borrowability_b"] for x in grp])), 4),
            "stability_gamma_mean": round(float(np.mean([x["stability_gamma"] for x in grp])), 4),
        }

    is_full = (
        not holdout_datasets
        and holdout_spec.is_empty
        and len(raw.get("wold_holdout_languages_excluded", [])) == 0
        and clics.get("wofam_holdout_excluded", 0) == 0
    )
    scope_lbl = "full cross-linguistic" if is_full else "Glottolog-filtered non-holdout"

    return {
        "schema_version": "concept-priors-v1",
        "sources": [
            (
                f"WOLD {scope_lbl} "
                f"({raw['wold_non_holdout_languages']} languages, {raw['wold_concept_count']} concepts)"
            ),
            (
                f"Lexibank {scope_lbl} cognacy turnover "
                f"({raw['lexibank_turnover_mapped_count']} mapped)"
            ),
            (
                f"CLICS3 {scope_lbl} "
                f"({clics['nodes']} nodes, {clics['edges']} edges, {clics['cluster_count']} clusters)"
            ),
        ],
        "wold_concept_count": raw["wold_concept_count"],
        "pos_class_distributions": pos_class_distributions,
        "category_pair_family_weights": clics["category_pair_family_weights"],
        "clics3_clusters": compact_clusters,
        "cluster_adjacency": cluster_adjacency,
        "concepts": temp_concepts,
    }


def compile_tonogenesis_priors(
    glottolog_tree: dict[str, tuple[str, str]],
    holdout_spec: CladeHoldoutSpec = CladeHoldoutSpec(),
) -> dict[str, Any]:
    """Compile tonogenesis_priors.json directly from tono_db (optionally holdout-filtered)."""
    idx_by_id: dict[str, dict[str, str]] = {}
    with (RAW_DIR / "tono_db" / "Tonogenesis_Index.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            idx_by_id[row["ID"].strip()] = row

    all_events = 0
    kept_events: list[dict[str, str]] = []
    with (RAW_DIR / "tono_db" / "Tonogenesis_Database.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            clean = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
            if not clean.get("ID") and not clean.get("Type"):
                continue
            all_events += 1
            meta = idx_by_id.get(clean.get("ID", ""), {})
            gc = meta.get("Glottocode", "")
            fam = meta.get("Family", "")
            lvar = clean.get("LanguageVariety", "") or meta.get("LanguageVariety", "")
            if not _is_holdout_language(gc, glottolog_tree, lvar, fam, holdout_spec=holdout_spec):
                kept_events.append(clean)

    by_type: Counter[str] = Counter()
    by_ordering: Counter[str] = Counter()
    effect_on_pitch: Counter[str] = Counter()
    height_counts: Counter[str] = Counter()
    contour_counts: Counter[str] = Counter()
    phonation_counts: Counter[str] = Counter()
    chao_counts: Counter[str] = Counter()
    onset_triggers: Counter[tuple[str, str, str, str, str]] = Counter()
    coda_triggers: Counter[tuple[str, str, str, str, str]] = Counter()

    for e in kept_events:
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
            norm = _normalize_chao_token(e["ChaoNumerals"])
            if norm is not None:
                chao_counts[norm] += 1
        if etype == "onset":
            onset_triggers[
                (
                    e.get("OnsetManner") or "any",
                    e.get("OnsetVoicing") or "any",
                    e.get("OnsetAspiration") or "any",
                    height,
                    f"{contour}|{eff}|{phon}",
                )
            ] += 1
        elif etype == "coda":
            coda_triggers[
                (
                    e.get("CodaManner") or "any",
                    e.get("CodaGlottal") or "any",
                    e.get("CodaPhonation") or "any",
                    height,
                    f"{contour}|{eff}|{phon}",
                )
            ] += 1

    def _normalize_triggers(
        counts: Counter[tuple[str, str, str, str, str]],
        key_fields: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        total = float(sum(counts.values())) or 1.0
        out: list[dict[str, Any]] = []
        for (k0, k1, k2, h, cep), cnt in counts.most_common():
            parts = cep.split("|")
            entry: dict[str, Any] = {
                key_fields[0]: k0,
                key_fields[1]: k1,
                key_fields[2]: k2,
                "tone_height": h,
                "contour": parts[0] if len(parts) > 0 else "unspecified",
                "effect_on_pitch": parts[1] if len(parts) > 1 else "unspecified",
                "phonation": parts[2] if len(parts) > 2 else "none",
                "count": int(cnt),
                "prob": round(float(cnt) / total, 6),
            }
            out.append(entry)
        return out

    holdout_excluded = all_events - len(kept_events)
    tono_scope = "full cross-linguistic" if (holdout_spec.is_empty and holdout_excluded == 0) else "non-holdout"
    return {
        "schema_version": "tonogenesis-priors-v1",
        "source": f"tono_db {tono_scope} (n={len(kept_events)} events; {holdout_excluded} holdout excluded)",
        "event_count": len(kept_events),
        "holdout_clade_events_excluded": holdout_excluded,
        "trigger_type_probs": _normalize_counter(dict(by_type)),
        "ordering_probs": _normalize_counter(dict(by_ordering)),
        "effect_on_pitch_probs": _normalize_counter(dict(effect_on_pitch)),
        "height_probs": _normalize_counter(dict(height_counts)),
        "contour_probs": _normalize_counter(dict(contour_counts)),
        "phonation_probs": _normalize_counter(dict(phonation_counts)),
        "chao_tone_probs": _normalize_counter(dict(chao_counts)),
        "onset_trigger_to_register": _normalize_triggers(
            onset_triggers,
            ("onset_manner", "onset_voicing", "onset_aspiration"),
        ),
        "coda_trigger_to_register": _normalize_triggers(
            coda_triggers,
            ("coda_manner", "coda_glottal", "coda_phonation"),
        ),
    }


def _build_stratified_sample(verif: dict[str, Any], target_n: int = 50) -> list[dict[str, Any]]:
    """Build a deterministic 50-item stratified sample across all 8 RuleFamilies."""
    pre_by_id = verif["pre_by_id"]
    all_cascades = verif["all_cascades"]
    holdout_ids = verif["holdout_cascade_ids"]
    by_fam: dict[str, list[Any]] = defaultdict(list)
    for r in verif["all_rules"]:
        by_fam[r.rule_family.value].append(r)

    for rf in by_fam:
        by_fam[rf].sort(key=lambda r: r.rule_id)

    fams = [rf.value for rf in RuleFamily]
    # Allocate counts proportionally with floor >= 3 per family so rare families are represented
    selected: list[Any] = []
    remaining_slots = target_n
    quotas: dict[str, int] = {}
    for rf in fams:
        q = min(len(by_fam[rf]), 4)
        quotas[rf] = q
        remaining_slots -= q

    while remaining_slots > 0:
        for rf in sorted(fams, key=lambda k: -len(by_fam[k])):
            if remaining_slots <= 0:
                break
            if quotas[rf] < len(by_fam[rf]):
                quotas[rf] += 1
                remaining_slots -= 1

    for rf in fams:
        pool = by_fam[rf]
        q = quotas[rf]
        step = max(1, len(pool) // max(1, q))
        picks = [pool[(i * step) % len(pool)] for i in range(q)]
        selected.extend(picks)

    sample: list[dict[str, Any]] = []
    for r in selected[:target_n]:
        pr = pre_by_id[r.rule_id]
        casc = all_cascades[r.cascade_id]
        sample.append(
            {
                "rule_id": r.rule_id,
                "shard_id": pr["shard_id"],
                "cascade_id": r.cascade_id,
                "macro_family": casc.macro_family,
                "is_holdout": r.cascade_id in holdout_ids,
                "tex_line": pr["tex_line"],
                "tex_raw": pr["tex_raw"],
                "text_converted": pr["text"],
                "atomic_rows": pr["atomic_rows"],
                "extracted_annotation": {
                    "step_order": r.step_order,
                    "rule_family": r.rule_family.value,
                    "conditioning_kind": r.conditioning_kind,
                    "prose_side_conditions": r.prose_side_conditions,
                    "has_algebraic_placeholder": r.has_algebraic_placeholder,
                    "bound_inventory_table_ids": casc.bound_inventory_table_ids,
                },
            }
        )
    return sample


def compile_all(
    *,
    holdout_datasets: Sequence[str] = DEFAULT_HELD_OUT_DATASETS,
    holdout_clades: Sequence[str] = DEFAULT_HELD_OUT_DIACHRONICA_CLADES,
) -> dict[str, Any]:
    """Run all 5 checks and write all bundled prior JSONs + audit_summary.json."""
    PRIORS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTIONS_DIR.mkdir(parents=True, exist_ok=True)

    ds_tuple = tuple(dict.fromkeys(d.strip() for d in holdout_datasets if d and d.strip()))
    clade_tuple = tuple(dict.fromkeys(c.strip() for c in holdout_clades if c and c.strip()))
    holdout_spec = build_clade_holdout_spec(clade_tuple)

    glottolog_tree = _load_glottolog_tree()
    verif = verify_and_load_diachronica(holdout_spec)
    diachronica_data, diach_diag = compile_diachronica_priors(verif, holdout_spec)
    inventory_data = compile_inventory_priors(glottolog_tree, holdout_spec)
    phonotactic_data = compile_phonotactic_priors(ds_tuple, holdout_spec)
    concept_data = compile_concept_priors(ds_tuple, holdout_spec)
    tonogenesis_data = compile_tonogenesis_priors(glottolog_tree, holdout_spec)

    tables: list[tuple[str, dict[str, Any]]] = [
        ("diachronica_priors.json", diachronica_data),
        ("inventory_priors.json", inventory_data),
        ("phonotactic_priors.json", phonotactic_data),
        ("concept_priors.json", concept_data),
        ("tonogenesis_priors.json", tonogenesis_data),
    ]

    file_records: dict[str, dict[str, Any]] = {}
    prior_table_sha256: dict[str, str] = {}
    total_bytes = 0
    for fname, payload in tables:
        out_path = PRIORS_OUT_DIR / fname
        nbytes = _write_compact_json(out_path, payload)
        digest = _sha256_bytes(out_path.read_bytes())
        file_records[fname] = {"sha256": digest, "bytes": nbytes}
        prior_table_sha256[fname] = digest
        total_bytes += nbytes

    bundle_hash_input = "|".join(f"{k}:{prior_table_sha256[k]}" for k in sorted(prior_table_sha256))
    bundle_sha256 = _sha256_bytes(bundle_hash_input.encode("utf-8"))

    manifest_payload = {
        "schema_version": "priors-manifest-v1",
        "priors_license": "CC-BY-NC-SA-4.0",
        "held_out_datasets": list(ds_tuple),
        "held_out_diachronica_clades": list(clade_tuple),
        "sources": {
            "diachronica": diachronica_data["source"],
            "inventory": inventory_data["sources"],
            "phonotactics": phonotactic_data["source"],
            "concepts": concept_data["sources"],
            "tonogenesis": tonogenesis_data["source"],
        },
        "total_bundle_bytes": total_bytes,
        "bundle_sha256": bundle_sha256,
        "prior_table_sha256": prior_table_sha256,
        "files": file_records,
    }
    manifest_path = PRIORS_OUT_DIR / "priors_manifest.json"
    manifest_bytes = _write_pretty_json(manifest_path, manifest_payload)
    total_bytes_with_manifest = total_bytes + manifest_bytes

    stratified_sample = _build_stratified_sample(verif, target_n=50)
    audit_summary = {
        "schema_version": "step2c-audit-summary-v1",
        "checks": {
            **verif["checks"],
            "check_4_empirical_compilation_complete": True,
            "check_5_audit_summary_emitted": True,
        },
        "diachronica_counts": diachronica_data["counts"],
        "dirichlet_alpha_0": diachronica_data["dirichlet_rule_family"],
        "minka_iterations": diach_diag["minka_iterations"],
        "exposure_diagnostics": {
            "segments_with_exposure_records": len(diachronica_data["segment_exposure"]),
            "segments_with_positive_bound_exposure": sum(
                1 for v in diachronica_data["segment_exposure"].values() if v["exposed_cascades"] > 0
            ),
            "anomaly_changed_gt_exposed_count": len(diachronica_data["exposure_anomalies"]),
            "anomalies": diachronica_data["exposure_anomalies"],
        },
        "top_30_canonical_bipa_transitions": diach_diag["top_30_bipa_transitions"],
        "bundled_prior_files": {
            **file_records,
            "priors_manifest.json": {
                "sha256": _sha256_bytes(manifest_path.read_bytes()),
                "bytes": manifest_bytes,
            },
        },
        "total_bundled_bytes": total_bytes_with_manifest,
        "total_bundled_mb": round(total_bytes_with_manifest / (1024.0 * 1024.0), 4),
        "stratified_50_item_sample": stratified_sample,
    }
    audit_path = EXTRACTIONS_DIR / "audit_summary.json"
    _write_pretty_json(audit_path, audit_summary)
    return audit_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compile and verify all 5 bundled SynthPhylo empirical prior tables. "
            "Defaults to full cross-linguistic coverage (0 held-out clades/datasets; "
            "non-family META_APPENDIX is always excluded)."
        )
    )
    parser.add_argument(
        "--holdout-datasets",
        default="",
        help="Comma-separated Lexibank dataset names recorded as held out (default: empty = 0 holdouts).",
    )
    parser.add_argument(
        "--holdout-clades",
        default="",
        help="Comma-separated real-language clades to exclude across Diachronica/BDPROTO/PHOIBLE/tono_db (default: empty = 0 holdouts).",
    )
    parser.add_argument(
        "--preset-holdouts",
        choices=("benchmark-v1",),
        default=None,
        help="Optional named holdout preset ('benchmark-v1' reproduces the legacy 5-clade/5-dataset holdout).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    ds_list = list(parse_csv_arg(args.holdout_datasets))
    clade_list = list(parse_csv_arg(args.holdout_clades))
    if args.preset_holdouts == "benchmark-v1":
        for d in LEGACY_HELD_OUT_DATASETS:
            if d not in ds_list:
                ds_list.append(d)
        for c in LEGACY_HELD_OUT_DIACHRONICA_CLADES:
            if c not in clade_list:
                clade_list.append(c)

    summary = compile_all(holdout_datasets=ds_list, holdout_clades=clade_list)
    print(
        json.dumps(
            {
                "checks": summary["checks"],
                "diachronica_counts": summary["diachronica_counts"],
                "total_bundled_mb": summary["total_bundled_mb"],
                "sample_len": len(summary["stratified_50_item_sample"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
