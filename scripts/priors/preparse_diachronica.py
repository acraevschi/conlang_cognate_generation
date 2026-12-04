#!/usr/bin/env python3
"""Step A Deterministic Pre-Parser for Index Diachronica (TeX + CSV).

Zero-LLM deterministic conversion of LaTeX/TIPA macros to NFC Unicode,
cross-checked against diachronica-data-1.csv (13,244 rows / 9,201 unique rule_ids),
plus extraction of global abbreviations, all 80 tabular blocks (TBL_001..TBL_080),
and partitioning into 40-48 balanced shards for Step B workers.
"""

from __future__ import annotations

import csv
import html
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / ".cache" / "raw_sources" / "diachronica"
OUT_DIR = REPO_ROOT / ".cache" / "diachronica_shards"

# Standard + Pogostick Man TIPA character mappings inside \ipa{...} / \textipa{...}
TIPA_CHARS: dict[str, str] = {
    "A": "ɑ",
    "B": "β",
    "C": "ɕ",
    "D": "ð",
    "E": "ɛ",
    "F": "ɸ",
    "G": "ɣ",
    "H": "ɦ",
    "I": "ɪ",
    "J": "ɲ",
    "K": "ʁ",
    "L": "ʎ",
    "M": "ɱ",
    "N": "ŋ",
    "O": "ɔ",
    "P": "ʔ",
    "Q": "ʕ",
    "R": "ɾ",
    "S": "ʃ",
    "T": "θ",
    "U": "ʊ",
    "V": "ʌ",
    "W": "ɯ",
    "X": "χ",
    "Y": "ʏ",
    "Z": "ʒ",
    "0": "ɵ",
    "1": "ɨ",
    "2": "ø",
    "3": "ɜ",
    "4": "ɾ",
    "5": "ɐ",
    "6": "ɒ",
    "7": "ɤ",
    "8": "ɵ",
    "9": "œ",
    "@": "ə",
    ":": "ː",
    ";": "ˑ",
    '"': "ˈ",
    "|": "ǀ",
    "!": "!",
    "g": "ɡ",
}

TIPA_MACROS: dict[str, str] = {
    "textbeltl": "ɬ",
    "textltailn": "ɲ",
    "textctz": "ʑ",
    "textbardotlessj": "ɟ",
    "textlyoghlig": "ɮ",
    "textcrh": "ħ",
    "textsoftsign": "ь",
    "texthardsign": "ъ",
    "textdoublebarpipe": "ǂ",
    "textturnw": "ʍ",
    "textturnmrleg": "ɰ",
    "textctn": "ȵ",
    "textcorner": "̚",
    "textrhoticity": "˞",
    "textturna": "ɐ",
    "textlhtlongi": "ɿ",
    "textraisevibyi": "ʅ",
    "textpolhook": "˛",
    "textasciitilde": "~",
    "textgreater": ">",
    "textless": "<",
    "textquotedblleft": "“",
    "textquoteleft": "‘",
    "textellipsis": "…",
    "textbackslash": "\\",
    "textrightarrow": "→",
    "textleftarrow": "←",
    "change": "→",
    "O": "∅",
    "ae": "æ",
    "oe": "œ",
    "o": "ø",
    "i": "ı",
    "j": "ȷ",
    "l": "ł",
    "L": "Ł",
    "aa": "å",
    "AA": "Å",
    "Omega": "Ω",
    "langle": "⟨",
    "rangle": "⟩",
    "LaTeX": "LaTeX",
    "tab": " ",
}

TIPA_SPECIAL_SEQ: dict[str, str] = {
    r"\;G": "ɢ",
    r"\;R": "ʀ",
    r"\;X": "χ",
    r"\;L": "ʟ",
    r"\;N": "ɴ",
    r"\;B": "ʙ",
    r"\!d": "ɗ",
    r"\!b": "ɓ",
    r"\!g": "ɠ",
    r"\!j": "ʄ",
    r"\!o": "ʘ",
    r"\:s": "ʂ",
    r"\:t": "ʈ",
    r"\:z": "ʐ",
    r"\:d": "ɖ",
    r"\:l": "ɭ",
    r"\:n": "ɳ",
    r"\:r": "ɽ",
    r"\:R": "ɻ",
    r"\:g": "ɡ",
    r"\:G": "ɣ",
    r"\*r": "ɾ",
}

COMBINING_ACCENTS: dict[str, str] = {
    "~": "\u0303",
    "'": "\u0301",
    "`": "\u0300",
    "^": "\u0302",
    '"': "\u0308",
    "=": "\u0304",
    ".": "\u0307",
    "v": "\u030c",
    "u": "\u0306",
    "c": "\u0327",
    "d": "\u0323",
    "r": "\u0325",
    "s": "\u0329",
    "textsubarch": "\u032f",
    "textsubring": "\u0325",
    "textsubsquare": "\u033b",
    "textsuperimposetilde": "\u0334",
    "textpolhook": "\u0328",
}

SUPERSCRIPT_MAP: dict[str, str] = {
    "h": "ʰ",
    "w": "ʷ",
    "j": "ʲ",
    "g": "ˠ",
    "G": "ˠ",
    "ɣ": "ˠ",
    "Q": "ˤ",
    "ʕ": "ˤ",
    "n": "ⁿ",
    "m": "ᵐ",
    "N": "ᵑ",
    "ŋ": "ᵑ",
    "l": "ˡ",
    "r": "ʳ",
    "P": "ˀ",
    "ʔ": "ˀ",
    "H": "ʱ",
    "ɥ": "ᶣ",
    "J": "ᶮ",
    "ɲ": "ᶮ",
    "s": "ˢ",
    "z": "ᶻ",
    "x": "ˣ",
    "χ": "ᵡ",
    "c": "ᶜ",
    "ç": "ᶜ",
    "ʃ": "ᶴ",
    "S": "ᶴ",
    "t": "ᵗ",
    "d": "ᵈ",
    "k": "ᵏ",
    "p": "ᵖ",
    "b": "ᵇ",
    "f": "ᶠ",
    "v": "ᵛ",
    "ə": "ᵊ",
    "@": "ᵊ",
    "i": "ⁱ",
    "u": "ᵘ",
    "ɨ": "ᶤ",
    "1": "ᶤ",
    "ɯ": "ᵚ",
    "W": "ᵚ",
    "0": "⁰",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "'": "ʼ",
}

HEADING_LEVELS = ("section", "subsection", "subsubsection", "paragraph", "subparagraph")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _read_braced(s: str, idx: int) -> tuple[str, int]:
    """Read {...} starting at s[idx] == '{', returning (inner, next_idx)."""
    assert idx < len(s) and s[idx] == "{"
    depth = 0
    start = idx + 1
    i = idx
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i], i + 1
        i += 1
    return s[start:], len(s)


def _strip_comments(line: str) -> str:
    """Strip unescaped % LaTeX comments (preserving \\%)."""
    i = 0
    while i < len(line):
        if line[i] == "\\":
            i += 2
            continue
        if line[i] == "%":
            return line[:i]
        i += 1
    return line


def latex_to_unicode(text: str, in_ipa: bool = False) -> str:
    """Deterministically convert Index Diachronica LaTeX/TIPA string to NFC Unicode."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "$" and not (i > 0 and text[i - 1] == "\\"):
            end = text.find("$", i + 1)
            if end != -1:
                inner = text[i + 1 : end]
                inner = inner.replace("_{", "").replace("^{", "").replace("_", "").replace("^", "").replace("}", "")
                out.append(latex_to_unicode(inner, in_ipa=False))
                i = end + 1
                continue

        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = text[i + 1]

            if nxt in ("\\", "{", "}", "#", "$", "%", "&", "_"):
                if nxt == "\\":
                    out.append(" ")
                else:
                    out.append(nxt)
                i += 2
                continue
            if nxt == " ":
                out.append(" ")
                i += 2
                continue

            if nxt in (";", "!", ":", "*") and i + 2 < n:
                if nxt == "!" and text[i + 2] == "{":
                    inner, next_i = _read_braced(text, i + 2)
                    out.append(latex_to_unicode(inner, in_ipa=in_ipa))
                    i = next_i
                    continue
                if nxt == "*" and text[i + 2] == "r":
                    out.append("ɾ")
                    i += 3
                    continue
                seq = text[i : i + 3]
                if seq in TIPA_SPECIAL_SEQ:
                    out.append(TIPA_SPECIAL_SEQ[seq])
                    i += 3
                    continue

            if nxt == "|" and i + 2 < n:
                mod = text[i + 2]
                if mod == "[" and i + 3 < n:
                    base = latex_to_unicode(text[i + 3], in_ipa=in_ipa)
                    out.append(base + "\u032a")
                    i += 4
                    continue
                if mod == "]" and i + 3 < n:
                    base = latex_to_unicode(text[i + 3], in_ipa=in_ipa)
                    out.append(base + "\u033a")
                    i += 4
                    continue
                if mod == "`" and i + 3 < n:
                    base = latex_to_unicode(text[i + 3], in_ipa=in_ipa)
                    out.append(base + "\u031e")
                    i += 4
                    continue
                if mod == "'" and i + 3 < n:
                    base = latex_to_unicode(text[i + 3], in_ipa=in_ipa)
                    out.append(base + "\u031d")
                    i += 4
                    continue
                if mod == "m" and i + 3 < n and text[i + 3] == "{":
                    inner, next_i = _read_braced(text, i + 3)
                    out.append(latex_to_unicode(inner, in_ipa=in_ipa) + "\u033c")
                    i = next_i
                    continue

            if nxt in ("~", "'", "`", "^", '"', "=", ".", "v", "u", "c", "d", "s") and (
                (nxt.isalpha() and (i + 2 >= n or not text[i + 2].isalpha())) or not nxt.isalpha()
            ):
                comb = COMBINING_ACCENTS[nxt]
                j = i + 2
                if j < n and text[j] == "*":
                    if nxt == "=":
                        comb = "\u0332"
                    elif nxt == "v":
                        comb = "\u032c"
                    elif nxt == "~":
                        comb = "\u0330"
                    j += 1
                while j < n and text[j] == " ":
                    j += 1
                if j < n and text[j] == "{":
                    inner, next_i = _read_braced(text, j)
                    conv = latex_to_unicode(inner, in_ipa=in_ipa)
                    if conv:
                        out.append(conv[0] + comb + conv[1:])
                    i = next_i
                    continue
                elif j < n and not nxt.isalpha():
                    conv = latex_to_unicode(text[j], in_ipa=in_ipa)
                    out.append(conv + comb)
                    i = j + 1
                    continue

            m = re.match(r"([a-zA-Z]+)", text[i + 1 :])
            if m:
                cmd = m.group(1)
                after = i + 1 + len(cmd)

                if cmd in ("ipa", "textipa"):
                    if after < n and text[after] == "{":
                        inner, next_i = _read_braced(text, after)
                        out.append(latex_to_unicode(inner, in_ipa=True))
                        i = next_i
                        continue
                if cmd in ("textit", "textbf", "texttt", "url", "text", "mbox", "emph"):
                    if after < n and text[after] == "{":
                        inner, next_i = _read_braced(text, after)
                        out.append(latex_to_unicode(inner, in_ipa=False))
                        i = next_i
                        continue
                if cmd in ("hspace", "vspace", "setcounter"):
                    if after < n and text[after] == "{":
                        _, next_i = _read_braced(text, after)
                        i = next_i
                        continue
                if cmd == "raisebox":
                    if after < n and text[after] == "{":
                        _, after2 = _read_braced(text, after)
                        if after2 < n and text[after2] == "{":
                            inner, next_i = _read_braced(text, after2)
                            out.append(latex_to_unicode(inner, in_ipa=in_ipa))
                            i = next_i
                            continue
                if cmd == "super":
                    if after < n and text[after] == "{":
                        inner, next_i = _read_braced(text, after)
                        conv = latex_to_unicode(inner, in_ipa=in_ipa)
                        out.append("".join(SUPERSCRIPT_MAP.get(c, c) for c in conv))
                        i = next_i
                        continue
                    j = after
                    while j < n and text[j] == " ":
                        j += 1
                    if j < n:
                        raw_ch = text[j]
                        if raw_ch == "\\":
                            m2 = re.match(r"\\([a-zA-Z]+)", text[j:])
                            if m2 and m2.group(1) in TIPA_MACROS:
                                sub_ch = TIPA_MACROS[m2.group(1)]
                                out.append(SUPERSCRIPT_MAP.get(sub_ch, sub_ch))
                                i = j + 1 + len(m2.group(1))
                                continue
                        conv = SUPERSCRIPT_MAP.get(raw_ch, SUPERSCRIPT_MAP.get(TIPA_CHARS.get(raw_ch, raw_ch), raw_ch))
                        out.append(conv)
                        i = j + 1
                        continue
                if cmd == "t":
                    j = after
                    if j < n and text[j] == "*":
                        j += 1
                    if j < n and text[j] == "{":
                        inner, next_i = _read_braced(text, j)
                        out.append(latex_to_unicode(inner, in_ipa=in_ipa))
                        i = next_i
                        continue
                if cmd == "r":
                    j = after
                    if j < n and text[j] == "*":
                        j += 1
                    if j < n and text[j] == "{":
                        inner, next_i = _read_braced(text, j)
                        conv = latex_to_unicode(inner, in_ipa=in_ipa)
                        if conv:
                            out.append(conv[0] + "\u0325" + conv[1:])
                        i = next_i
                        continue
                if cmd in COMBINING_ACCENTS:
                    comb = COMBINING_ACCENTS[cmd]
                    j = after
                    if j < n and text[j] == "*":
                        j += 1
                    while j < n and text[j] == " ":
                        j += 1
                    if j < n and text[j] == "{":
                        inner, next_i = _read_braced(text, j)
                        conv = latex_to_unicode(inner, in_ipa=in_ipa)
                        if cmd == "textsuperimposetilde" and conv == "l":
                            out.append("ɫ")
                        elif cmd == "textsubarch" and len(conv) >= 1:
                            out.append(conv + comb)
                        elif len(conv) >= 1:
                            out.append(conv[0] + comb + conv[1:])
                        i = next_i
                        continue
                if cmd in TIPA_MACROS:
                    out.append(TIPA_MACROS[cmd])
                    if after + 1 < n and text[after : after + 2] == "\\ ":
                        out.append(" ")
                        i = after + 2
                    else:
                        i = after
                    continue
                if cmd in ("it", "bf", "sc", "rm", "tt", "clearpage", "newpage", "item"):
                    i = after
                    continue
                i = after
                continue

        if ch == "{":
            inner, next_i = _read_braced(text, i)
            out.append(latex_to_unicode(inner, in_ipa=in_ipa))
            i = next_i
            continue
        if ch == "}":
            i += 1
            continue

        if text[i : i + 2] == "``":
            out.append("“")
            i += 2
            continue
        if text[i : i + 2] == "''":
            out.append("”")
            i += 2
            continue
        if not in_ipa and text[i : i + 3] == "---":
            out.append("—")
            i += 3
            continue
        if not in_ipa and text[i : i + 2] == "--":
            out.append("–")
            i += 2
            continue

        if in_ipa:
            if ch == "~":
                out.append("\u0303")
            elif ch == "'":
                out.append("ʼ")
            elif text[i : i + 2] == "||":
                out.append("ǁ")
                i += 2
                continue
            else:
                out.append(TIPA_CHARS.get(ch, ch))
        else:
            out.append(ch)
        i += 1

    res = "".join(out)
    res = re.sub(r"\s+", " ", res).strip()
    return nfc(res)


def _extract_heading_arg(line: str, cmd: str) -> str | None:
    m = re.match(rf"\s*\\{cmd}\*?\{{", line)
    if not m:
        return None
    inner, _ = _read_braced(line, m.end() - 1)
    return latex_to_unicode(inner, in_ipa=False)


def extract_global_abbreviations(lines: list[str]) -> dict[str, Any]:
    """Parse Key to Abbreviations (L100-136) into structured JSON."""
    cover_classes: dict[str, str] = {}
    notation_symbols: dict[str, str] = {}
    raw_entries: list[dict[str, Any]] = []

    for idx in range(99, 136):
        ln = idx + 1
        raw = lines[idx].strip()
        if not raw or raw.startswith("\\section"):
            continue
        conv = latex_to_unicode(_strip_comments(raw), in_ipa=False)
        conv = conv.replace("clearpage", "").strip()
        if "=" in conv:
            lhs, rhs = conv.split("=", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()
            raw_entries.append({"tex_line": ln, "symbol": lhs, "meaning": rhs})
            if len(lhs) == 1 and lhs.isupper() and lhs not in ("O",):
                cover_classes[lhs] = rhs
            elif lhs == "Ḱ":
                cover_classes[lhs] = rhs
            elif lhs == "O":
                cover_classes["O"] = rhs
            else:
                notation_symbols[lhs] = rhs

    # Note: \O\ became ∅ on L112 while O = Obstruent on L126
    return {
        "source_lines": "L100-L136",
        "cover_classes": cover_classes,
        "notation_symbols": notation_symbols,
        "entries": raw_entries,
    }


def _split_tabular_cells(row_str: str) -> list[str]:
    """Split a LaTeX tabular row on unescaped &."""
    cells: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(row_str):
        if row_str[i] == "\\" and i + 1 < len(row_str):
            cur.append(row_str[i : i + 2])
            i += 2
            continue
        if row_str[i] == "&":
            cells.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(row_str[i])
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _extract_tokens_from_cell(cell_unicode: str) -> list[str]:
    """Extract clean phonological tokens from a converted inventory cell."""
    if not cell_unicode:
        return []
    cleaned = cell_unicode
    # Remove bracketed notes/questions while keeping content inside parens cleanly split
    cleaned = cleaned.replace("~", " ").replace("/", " ")
    tokens: list[str] = []
    for tok in cleaned.split():
        tok = tok.strip(",;.")
        if not tok or tok in ("?", "—", "–", "-", "∅"):
            continue
        tokens.append(nfc(tok))
    return tokens


def parse_inventory_tables(lines: list[str]) -> dict[str, Any]:
    """Parse all \\begin{tabular} blocks into TBL_001..TBL_080 with heading & line context."""
    tables: list[dict[str, Any]] = []
    path_stack: dict[str, str] = {}
    i = 0
    tbl_idx = 0

    while i < len(lines):
        line = lines[i]
        for level, cmd in enumerate(HEADING_LEVELS):
            h = _extract_heading_arg(line, cmd)
            if h is not None:
                path_stack[cmd] = h
                for sub_cmd in HEADING_LEVELS[level + 1 :]:
                    path_stack.pop(sub_cmd, None)

        if "\\begin{tabular}" in line:
            tbl_idx += 1
            table_id = f"TBL_{tbl_idx:03d}"
            start_ln = i + 1
            block_lines: list[str] = [line]
            j = i + 1
            while j < len(lines) and "\\end{tabular}" not in lines[j]:
                block_lines.append(lines[j])
                j += 1
            if j < len(lines):
                block_lines.append(lines[j])
            end_ln = min(j + 1, len(lines))

            # Context lines before/after
            ctx_before = [
                latex_to_unicode(_strip_comments(lines[k]), in_ipa=False)
                for k in range(max(0, i - 3), i)
                if lines[k].strip() and not lines[k].strip().startswith("%")
            ]
            ctx_after = [
                latex_to_unicode(_strip_comments(lines[k]), in_ipa=False)
                for k in range(j + 1, min(len(lines), j + 4))
                if lines[k].strip() and not lines[k].strip().startswith("%")
            ]

            # Parse tabular body
            raw_block = "\n".join(block_lines)
            # Remove \begin{center}, \begin{tabular}{...}, \end{tabular}, \end{center}
            body = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", raw_block)
            body = body.replace("\\begin{center}", "").replace("\\end{tabular}", "").replace("\\end{center}", "")
            # Split rows on \\
            raw_rows = re.split(r"\\\\", body)
            parsed_rows: list[list[str]] = []
            has_change = False
            for r in raw_rows:
                r_clean = _strip_comments(r).replace("\\hline", "").strip()
                if not r_clean:
                    continue
                if "\\change" in r_clean or "\\textrightarrow" in r_clean:
                    has_change = True
                raw_cells = _split_tabular_cells(r_clean)
                conv_cells = [latex_to_unicode(c, in_ipa=False) for c in raw_cells]
                if any(conv_cells):
                    parsed_rows.append(conv_cells)

            col_headers = parsed_rows[0] if parsed_rows else []
            data_rows = parsed_rows[1:] if len(parsed_rows) > 1 else []
            phoneme_tokens: list[str] = []
            seen_tok: set[str] = set()
            if not has_change:
                for r in data_rows:
                    for c in r[1:]:
                        for tok in _extract_tokens_from_cell(c):
                            if tok not in seen_tok:
                                seen_tok.add(tok)
                                phoneme_tokens.append(tok)

            section_path = [path_stack[k] for k in HEADING_LEVELS if k in path_stack]
            tables.append(
                {
                    "table_id": table_id,
                    "table_kind": "syllable_change_table" if has_change else "phoneme_inventory",
                    "tex_line_start": start_ln,
                    "tex_line_end": end_ln,
                    "section_path": section_path,
                    "context_before": ctx_before,
                    "context_after": ctx_after,
                    "column_headers": col_headers,
                    "rows": data_rows,
                    "phoneme_tokens": phoneme_tokens,
                    "phoneme_count": len(phoneme_tokens),
                }
            )
            i = j + 1
            continue
        i += 1

    return {"table_count": len(tables), "tables": tables}


def load_csv_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    csv_path = RAW_DIR / "diachronica-data-1.csv"
    rows: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for idx, raw in enumerate(csv.DictReader(f)):
            rid = nfc(html.unescape(raw["ID"]).strip())
            txt = nfc(html.unescape(raw["Text"]).strip())
            frm = nfc(html.unescape(raw["From"]).strip())
            to = nfc(html.unescape(raw["To"]).strip())
            ctx = nfc(html.unescape(raw["Context"]).strip())
            row = {
                "csv_row_index": idx,
                "rule_id": rid,
                "text": txt,
                "from": frm,
                "to": to,
                "context": ctx,
            }
            rows.append(row)
            if rid not in grouped:
                ordered_ids.append(rid)
                grouped[rid] = {
                    "rule_id": rid,
                    "text": txt,
                    "atomic_rows": [],
                }
            grouped[rid]["atomic_rows"].append(
                {"csv_row_index": idx, "from": frm, "to": to, "context": ctx}
            )
    return rows, [grouped[rid] for rid in ordered_ids]


def align_rules_to_tex(lines: list[str], csv_rules: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically align all 9,201 unique CSV rule_ids onto exact .tex lines."""
    in_tab = False
    tex_candidates: list[dict[str, Any]] = []
    path_stack: dict[str, str] = {}

    for idx, raw_line in enumerate(lines):
        ln = idx + 1
        if ln < 137:
            continue
        if "\\begin{tabular}" in raw_line:
            in_tab = True
        if "\\end{tabular}" in raw_line:
            in_tab = False
            continue
        if in_tab:
            continue
        for level, cmd in enumerate(HEADING_LEVELS):
            h = _extract_heading_arg(raw_line, cmd)
            if h is not None:
                path_stack[cmd] = h
                for sub_cmd in HEADING_LEVELS[level + 1 :]:
                    path_stack.pop(sub_cmd, None)
        cleaned = _strip_comments(raw_line)
        if "\\change" in cleaned or "\\textrightarrow" in cleaned or "\\rightarrow" in cleaned:
            conv = latex_to_unicode(cleaned, in_ipa=False)
            tex_candidates.append(
                {
                    "tex_line": ln,
                    "tex_raw": raw_line,
                    "tex_converted": conv,
                    "section_path": [path_stack[k] for k in HEADING_LEVELS if k in path_stack],
                }
            )

    def norm_cmp(s: str) -> str:
        s = re.sub(r"\s+", "", s)
        s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        return nfc(s).lower()

    N = len(csv_rules)
    M = len(tex_candidates)
    cn_list = [norm_cmp(c["text"]) for c in csv_rules]
    tn_list = [norm_cmp(t["tex_converted"]) for t in tex_candidates]

    band_low, band_high = -25, 60
    NEG_INF = -1e9
    dp: dict[tuple[int, int], float] = {(0, 0): 0.0}
    back: dict[tuple[int, int], int] = {}

    for j in range(1, min(band_high + 1, M + 1)):
        dp[(0, j)] = -0.1 * j
        back[(0, j)] = 2

    for i in range(1, N + 1):
        j_min = max(0, i + band_low)
        j_max = min(M, i + band_high)
        for j in range(j_min, j_max + 1):
            best = NEG_INF
            op = 0
            if (i - 1, j) in dp:
                cand = dp[(i - 1, j)] - 1.5
                if cand > best:
                    best, op = cand, 3
            if (i, j - 1) in dp:
                cand = dp[(i, j - 1)] - 0.1
                if cand > best:
                    best, op = cand, 2
            if j > 0 and (i - 1, j - 1) in dp:
                cn, tn = cn_list[i - 1], tn_list[j - 1]
                if cn == tn:
                    sim = 2.0
                else:
                    sim = 1.5 * SequenceMatcher(None, cn[:60], tn[:60]).ratio() - 0.3
                cand = dp[(i - 1, j - 1)] + sim
                if cand > best:
                    best, op = cand, 1
            if op:
                dp[(i, j)] = best
                back[(i, j)] = op

    end_j = max(
        range(max(0, N + band_low), min(M, N + band_high) + 1),
        key=lambda jj: dp.get((N, jj), NEG_INF),
    )
    matches: list[tuple[int, int]] = []
    skipped_tex_idx: list[int] = []
    unmatched_csv_idx: list[int] = []
    i, j = N, end_j
    for jj in range(M - 1, end_j - 1, -1):
        skipped_tex_idx.append(jj)
    while i > 0 or j > 0:
        op = back[(i, j)]
        if op == 1:
            matches.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == 2:
            skipped_tex_idx.append(j - 1)
            j -= 1
        else:
            unmatched_csv_idx.append(i - 1)
            i -= 1

    matches.reverse()
    skipped_tex_idx.reverse()
    unmatched_csv_idx.reverse()

    assert len(unmatched_csv_idx) == 0, f"Unmatched CSV rules: {len(unmatched_csv_idx)}"
    assert len(matches) == N

    aligned_rules: list[dict[str, Any]] = []
    exact_cnt = 0
    for ci, tj in matches:
        cr = csv_rules[ci]
        tx = tex_candidates[tj]
        is_exact = cn_list[ci] == tn_list[tj]
        if is_exact:
            exact_cnt += 1
        sim = 1.0 if is_exact else round(SequenceMatcher(None, cn_list[ci][:80], tn_list[tj][:80]).ratio(), 4)
        aligned_rules.append(
            {
                "rule_id": cr["rule_id"],
                "text": cr["text"],
                "tex_line": tx["tex_line"],
                "tex_raw": tx["tex_raw"],
                "tex_converted": tx["tex_converted"],
                "section_path": tx["section_path"],
                "match_exact": is_exact,
                "match_similarity": sim,
                "atomic_rows": cr["atomic_rows"],
            }
        )

    stats = {
        "total_csv_atomic_rows": sum(len(r["atomic_rows"]) for r in aligned_rules),
        "unique_rule_ids": len(aligned_rules),
        "csv_coverage_rate": 1.0,
        "tex_candidates_count": M,
        "exact_normalized_matches": exact_cnt,
        "skipped_non_csv_tex_lines": [
            {"tex_line": tex_candidates[tj]["tex_line"], "text": tex_candidates[tj]["tex_converted"]}
            for tj in skipped_tex_idx
        ],
    }
    return aligned_rules, stats


def _find_heading_blocks(lines: list[str], start_ln: int, end_ln: int, cmd: str) -> list[tuple[int, int, str]]:
    """Return [(block_start_ln, block_end_ln, heading_title), ...] within [start_ln, end_ln]."""
    starts: list[tuple[int, str]] = []
    for ln in range(start_ln, end_ln + 1):
        h = _extract_heading_arg(lines[ln - 1], cmd)
        if h is not None:
            starts.append((ln, h))
    if not starts:
        return []
    blocks: list[tuple[int, int, str]] = []
    if starts[0][0] > start_ln:
        blocks.append((start_ln, starts[0][0] - 1, "_preamble"))
    for idx, (s, title) in enumerate(starts):
        e = starts[idx + 1][0] - 1 if idx + 1 < len(starts) else end_ln
        blocks.append((s, e, title))
    return blocks


def build_atomic_units(lines: list[str], max_unit_lines: int = 430) -> list[dict[str, Any]]:
    """Split L137..end along TeX heading hierarchy so no unit exceeds max_unit_lines (when headings exist)."""
    units: list[dict[str, Any]] = []
    sec_blocks = _find_heading_blocks(lines, 137, len(lines), "section")

    def split_recursive(s: int, e: int, title: str, level_idx: int, parent_section: str) -> None:
        if e - s + 1 <= max_unit_lines or level_idx >= len(HEADING_LEVELS):
            units.append({"start_ln": s, "end_ln": e, "title": title, "section": parent_section})
            return
        sub_blocks = _find_heading_blocks(lines, s, e, HEADING_LEVELS[level_idx])
        if len(sub_blocks) <= 1:
            split_recursive(s, e, title, level_idx + 1, parent_section)
            return
        # Merge small preamble with first real subsection if tiny
        merged: list[tuple[int, int, str]] = []
        for bs, be, btitle in sub_blocks:
            if merged and btitle == "_preamble":
                merged.append((bs, be, btitle))
            elif merged and merged[-1][2] == "_preamble" and (be - merged[-1][0] + 1) <= max_unit_lines:
                ps, _, _ = merged.pop()
                merged.append((ps, be, f"{title} / {btitle}"))
            else:
                merged.append((bs, be, f"{title} / {btitle}" if btitle != "_preamble" else title))
        for bs, be, btitle in merged:
            split_recursive(bs, be, btitle, level_idx + 1, parent_section)

    for s, e, sec_title in sec_blocks:
        split_recursive(s, e, sec_title, 1, sec_title)
    return units


def pack_shards(
    units: list[dict[str, Any]],
    target_shards: int = 44,
    min_lines: int = 150,
    max_lines: int = 450,
) -> list[dict[str, Any]]:
    """Greedily pack adjacent atomic units into balanced shards (40-48 target range, 150-500 lines)."""
    total_lines = sum(u["end_ln"] - u["start_ln"] + 1 for u in units)
    ideal = total_lines / target_shards  # ~299 lines

    shards: list[dict[str, Any]] = []
    cur_units: list[dict[str, Any]] = []
    cur_len = 0

    for u in units:
        ulen = u["end_ln"] - u["start_ln"] + 1
        same_section = bool(cur_units and cur_units[-1]["section"] == u["section"])
        if cur_units and cur_len >= min_lines and (
            cur_len + ulen > max_lines
            or (not same_section and cur_len >= int(ideal * 0.72))
            or (cur_len >= ideal * 0.90 and cur_len + ulen > ideal * 1.15)
        ):
            shards.append(
                {
                    "start_ln": cur_units[0]["start_ln"],
                    "end_ln": cur_units[-1]["end_ln"],
                    "sections": list(dict.fromkeys(x["section"] for x in cur_units)),
                    "unit_titles": [x["title"] for x in cur_units],
                }
            )
            cur_units = []
            cur_len = 0
        cur_units.append(u)
        cur_len += ulen

    if cur_units:
        if cur_len < min_lines and shards and (shards[-1]["end_ln"] - shards[-1]["start_ln"] + 1 + cur_len) <= max_lines:
            prev = shards.pop()
            shards.append(
                {
                    "start_ln": prev["start_ln"],
                    "end_ln": cur_units[-1]["end_ln"],
                    "sections": list(dict.fromkeys(prev["sections"] + [x["section"] for x in cur_units])),
                    "unit_titles": prev["unit_titles"] + [x["title"] for x in cur_units],
                }
            )
        else:
            shards.append(
                {
                    "start_ln": cur_units[0]["start_ln"],
                    "end_ln": cur_units[-1]["end_ln"],
                    "sections": list(dict.fromkeys(x["section"] for x in cur_units)),
                    "unit_titles": [x["title"] for x in cur_units],
                }
            )
    return shards


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in OUT_DIR.glob("shard_*.json"):
        stale.unlink()
    lines = (RAW_DIR / "index-diachronica.tex").read_text(encoding="utf-8").splitlines()

    # 1. Global abbreviations
    abbrev_doc = extract_global_abbreviations(lines)
    (OUT_DIR / "global_abbreviations.json").write_text(
        json.dumps(abbrev_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 2. Inventory tables (TBL_001..TBL_080)
    tables_doc = parse_inventory_tables(lines)
    (OUT_DIR / "inventory_tables.json").write_text(
        json.dumps(tables_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tables_by_id = {t["table_id"]: t for t in tables_doc["tables"]}

    # 3. Load CSV + deterministically map onto TeX lines
    csv_rows, csv_rules = load_csv_rows()
    aligned_rules, align_stats = align_rules_to_tex(lines, csv_rules)
    assert align_stats["total_csv_atomic_rows"] == 13244, align_stats
    assert align_stats["unique_rule_ids"] == 9201, align_stats

    # 4. Partition into 40-48 balanced shards
    units = build_atomic_units(lines, max_unit_lines=380)
    shards = pack_shards(units, target_shards=44, min_lines=150, max_lines=450)
    assert 40 <= len(shards) <= 48, f"Expected 40-48 shards, got {len(shards)}"

    # Map rules & tables to shards
    rules_by_line = {}
    for r in aligned_rules:
        rules_by_line.setdefault(r["tex_line"], []).append(r)

    shard_index: list[dict[str, Any]] = []
    assigned_rule_count = 0
    assigned_atomic_count = 0

    for idx, sh in enumerate(shards, 1):
        shard_id = f"shard_{idx:02d}"
        s_ln, e_ln = sh["start_ln"], sh["end_ln"]

        # Tables in scope: any table inside [s_ln, e_ln] PLUS root/preceding tables in the same \section(s)
        in_scope_tables: list[dict[str, Any]] = []
        seen_tids: set[str] = set()
        shard_secs = set(sh["sections"])
        for t in tables_doc["tables"]:
            t_sec = t["section_path"][0] if t["section_path"] else ""
            in_range = s_ln <= t["tex_line_start"] <= e_ln
            preceding_section_table = (t_sec in shard_secs) and (t["tex_line_start"] <= e_ln)
            if (in_range or preceding_section_table) and t["table_id"] not in seen_tids:
                seen_tids.add(t["table_id"])
                in_scope_tables.append(
                    {
                        "table_id": t["table_id"],
                        "table_kind": t["table_kind"],
                        "tex_line_start": t["tex_line_start"],
                        "tex_line_end": t["tex_line_end"],
                        "section_path": t["section_path"],
                        "phoneme_tokens": t["phoneme_tokens"],
                    }
                )

        # Rules in this shard
        shard_rules: list[dict[str, Any]] = []
        for ln in range(s_ln, e_ln + 1):
            for r in rules_by_line.get(ln, []):
                r["shard_id"] = shard_id
                r["in_scope_table_ids"] = [t["table_id"] for t in in_scope_tables]
                shard_rules.append(
                    {
                        "rule_id": r["rule_id"],
                        "tex_line": r["tex_line"],
                        "section_path": r["section_path"],
                        "text": r["text"],
                        "atomic_rows": r["atomic_rows"],
                    }
                )
                assigned_rule_count += 1
                assigned_atomic_count += len(r["atomic_rows"])

        numbered_lines = [{"line": ln, "text": lines[ln - 1]} for ln in range(s_ln, e_ln + 1)]
        shard_payload = {
            "shard_id": shard_id,
            "line_start": s_ln,
            "line_end": e_ln,
            "line_count": e_ln - s_ln + 1,
            "sections_covered": sh["sections"],
            "unit_titles": sh["unit_titles"],
            "global_abbreviations": abbrev_doc["cover_classes"],
            "table_ids_in_scope": [t["table_id"] for t in in_scope_tables],
            "tables_in_scope": in_scope_tables,
            "rule_count": len(shard_rules),
            "atomic_row_count": sum(len(r["atomic_rows"]) for r in shard_rules),
            "rules": shard_rules,
            "numbered_tex_lines": numbered_lines,
        }
        (OUT_DIR / f"{shard_id}.json").write_text(
            json.dumps(shard_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        shard_index.append(
            {
                "shard_id": shard_id,
                "line_start": s_ln,
                "line_end": e_ln,
                "line_count": e_ln - s_ln + 1,
                "sections_covered": sh["sections"],
                "table_ids_in_scope": [t["table_id"] for t in in_scope_tables],
                "rule_count": len(shard_rules),
                "atomic_row_count": shard_payload["atomic_row_count"],
            }
        )

    assert assigned_rule_count == 9201, f"Assigned rules {assigned_rule_count} != 9201"
    assert assigned_atomic_count == 13244, f"Assigned atomic rows {assigned_atomic_count} != 13244"

    preparsed_doc = {
        "stats": {
            **align_stats,
            "table_count": tables_doc["table_count"],
            "shard_count": len(shards),
        },
        "shards": shard_index,
        "rules": aligned_rules,
    }
    (OUT_DIR / "preparsed_rules.json").write_text(
        json.dumps(preparsed_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    line_counts = [s["line_count"] for s in shard_index]
    print(
        f"SUCCESS: {len(shards)} shards (lines min={min(line_counts)}, max={max(line_counts)}), "
        f"{tables_doc['table_count']} tables, "
        f"{assigned_rule_count}/9201 unique rule_ids ({assigned_atomic_count}/13244 CSV rows = 100.00% coverage, "
        f"{align_stats['exact_normalized_matches']} exact TeX-CSV matches)"
    )


if __name__ == "__main__":
    main()
