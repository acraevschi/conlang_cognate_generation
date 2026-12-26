"""Part I walkthrough renderer: Reconstructing Unwritten Ancestors — The Unsupervised LLM Harness.

Visual-first scrollytelling infographic for historical and quantitative linguists.
Uses ONLY Python standard library modules (`html`, `json`) and semantic theme
CSS custom properties inherited from `html_renderer.py`. Zero runtime coupling
to `cognate_reconstruction`, `lingpy`, `scipy`, `matplotlib`, or `PIL`.
"""

from __future__ import annotations

import html
import json
from typing import Any

PART1_CHAPTERS: tuple[dict[str, str], ...] = (
    {
        "id": "wt1-ch1",
        "number": "01",
        "short_label": "Comparative Method",
        "title": "The Comparative Method: Regularity Beats Surface Similarity",
    },
    {
        "id": "wt1-ch2",
        "number": "02",
        "short_label": "Hard Problem & Seq2Seq",
        "title": "Why Modeling It Is Hard & Supervised Neural Models",
    },
    {
        "id": "wt1-ch3",
        "number": "03",
        "short_label": "Supervised Catch-22",
        "title": "The Supervised Catch-22: Circular When Solved",
    },
    {
        "id": "wt1-ch4",
        "number": "04",
        "short_label": "LLM + Harness",
        "title": "Unsupervised LLM + Deterministic Harness",
    },
    {
        "id": "wt1-ch5",
        "number": "05",
        "short_label": "Contamination Trap",
        "title": "The Pretraining Contamination Trap",
    },
)


def get_part1_chapters() -> list[dict[str, str]]:
    """Return a mutable copy of the Part I chapter metadata descriptors."""
    return [dict(ch) for ch in PART1_CHAPTERS]


# ---------------------------------------------------------------------------
# Verified Static Datasets (Zero Runtime Imports)
# ---------------------------------------------------------------------------

# Authentic 5-concept x 4-daughter Polynesian miniature extracted from
# benchmarks/polynesian.json (Lexibank walworthpolynesian).
_POLY_MINI_ROWS: tuple[dict[str, Any], ...] = (
    {
        "concept_id": "1252",
        "gloss": "HOUSE",
        "cog_id": "walworthpolynesian:342",
        "gold_ppn": "*f a l e",
        "comp_tag": "✓ Regular vector",
        "majority_guess": "*f a l e",
        "majority_verdict": "ok_coincidental",
        "majority_tag": "✓ Luck (3/4 keep f, l)",
        "forms": {
            "Tongan": [
                {"tok": "f", "corr": "f_initial"},
                {"tok": "a", "corr": None},
                {"tok": "l", "corr": "l_medial"},
                {"tok": "e", "corr": None},
            ],
            "Samoan": [
                {"tok": "f", "corr": "f_initial"},
                {"tok": "a", "corr": None},
                {"tok": "l", "corr": "l_medial"},
                {"tok": "e", "corr": None},
            ],
            "Maori": [
                {"tok": "f", "corr": "f_initial"},
                {"tok": "a", "corr": None},
                {"tok": "r", "corr": "l_medial"},
                {"tok": "e", "corr": None},
            ],
            "Hawaiian": [
                {"tok": "h", "corr": "f_initial"},
                {"tok": "a", "corr": None},
                {"tok": "l", "corr": "l_medial"},
                {"tok": "e", "corr": None},
            ],
        },
    },
    {
        "concept_id": "221",
        "gloss": "FIRE",
        "cog_id": "walworthpolynesian:29",
        "gold_ppn": "*a f i",
        "comp_tag": "✓ *f > h / _{i,o,u}",
        "majority_guess": "*a [f / h] i",
        "majority_verdict": "tie",
        "majority_tag": "⚠ 2-vs-2 split (f vs h)",
        "forms": {
            "Tongan": [
                {"tok": "a", "corr": None},
                {"tok": "f", "corr": "f_before_i"},
                {"tok": "i", "corr": None},
            ],
            "Samoan": [
                {"tok": "a", "corr": None},
                {"tok": "f", "corr": "f_before_i"},
                {"tok": "i", "corr": None},
            ],
            "Maori": [
                {"tok": "a", "corr": None},
                {"tok": "h", "corr": "f_before_i"},
                {"tok": "i", "corr": None},
            ],
            "Hawaiian": [
                {"tok": "a", "corr": None},
                {"tok": "h", "corr": "f_before_i"},
                {"tok": "i", "corr": None},
            ],
        },
    },
    {
        "concept_id": "1221",
        "gloss": "NOSE",
        "cog_id": "walworthpolynesian:55",
        "gold_ppn": "*i s u",
        "comp_tag": "✓ (h,s,h,h) → *s",
        "majority_guess": "*i h u",
        "majority_verdict": "wrong",
        "majority_tag": "✗ 3 h outvotes 1 s",
        "forms": {
            "Tongan": [
                {"tok": "i", "corr": None},
                {"tok": "h", "corr": "s_debucc"},
                {"tok": "u", "corr": None},
            ],
            "Samoan": [
                {"tok": "i", "corr": None},
                {"tok": "s", "corr": "s_debucc"},
                {"tok": "u", "corr": None},
            ],
            "Maori": [
                {"tok": "i", "corr": None},
                {"tok": "h", "corr": "s_debucc"},
                {"tok": "u", "corr": None},
            ],
            "Hawaiian": [
                {"tok": "i", "corr": None},
                {"tok": "h", "corr": "s_debucc"},
                {"tok": "u", "corr": None},
            ],
        },
    },
    {
        "concept_id": "1392",
        "gloss": "LOUSE",
        "cog_id": "walworthpolynesian:46",
        "gold_ppn": "*k u t u",
        "comp_tag": "✓ Drag chain *k>ʔ, *t>k",
        "majority_guess": "*[k / ʔ] u t u",
        "majority_verdict": "tie",
        "majority_tag": "⚠ Tie + *t>k trap",
        "forms": {
            "Tongan": [
                {"tok": "k", "corr": "k_glottal"},
                {"tok": "u", "corr": None},
                {"tok": "t", "corr": "t_shift"},
                {"tok": "u", "corr": None},
            ],
            "Samoan": [
                {"tok": "ʔ", "corr": "k_glottal"},
                {"tok": "u", "corr": None},
                {"tok": "t", "corr": "t_shift"},
                {"tok": "u", "corr": None},
            ],
            "Maori": [
                {"tok": "k", "corr": "k_glottal"},
                {"tok": "u", "corr": None},
                {"tok": "t", "corr": "t_shift"},
                {"tok": "u", "corr": None},
            ],
            "Hawaiian": [
                {"tok": "ʔ", "corr": "k_glottal"},
                {"tok": "u", "corr": None},
                {"tok": "k", "corr": "t_shift"},
                {"tok": "u", "corr": None},
            ],
        },
    },
    {
        "concept_id": "1408",
        "gloss": "HEAR",
        "cog_id": "walworthpolynesian:90",
        "gold_ppn": "*r o ŋ o",
        "comp_tag": "✓ Strip +; (n,l,r,l)→*r",
        "majority_guess": "*[fe/faʔa+] l o ŋ o",
        "majority_verdict": "wrong",
        "majority_tag": "✗ Prefix + l/r collapse",
        "forms": {
            "Tongan": [
                {"tok": "fe+", "corr": "prefix_seam", "is_prefix": True},
                {"tok": "n", "corr": "r_liquid"},
                {"tok": "o", "corr": None},
                {"tok": "ŋ", "corr": "ng_nasal"},
                {"tok": "o", "corr": None},
            ],
            "Samoan": [
                {"tok": "faʔa+", "corr": "prefix_seam", "is_prefix": True},
                {"tok": "l", "corr": "r_liquid"},
                {"tok": "o", "corr": None},
                {"tok": "ŋ", "corr": "ng_nasal"},
                {"tok": "o", "corr": None},
            ],
            "Maori": [
                {"tok": "r", "corr": "r_liquid"},
                {"tok": "o", "corr": None},
                {"tok": "ŋ", "corr": "ng_nasal"},
                {"tok": "o", "corr": None},
            ],
            "Hawaiian": [
                {"tok": "hoʔo+", "corr": "prefix_seam", "is_prefix": True},
                {"tok": "l", "corr": "r_liquid"},
                {"tok": "o", "corr": None},
                {"tok": "n", "corr": "ng_nasal"},
                {"tok": "o", "corr": None},
            ],
        },
    },
)

_POLY_CORRESPONDENCES: dict[str, dict[str, str]] = {
    "s_debucc": {
        "vector": "(h, s, h, h)",
        "proto": "*s",
        "label": "Merger Disambiguation (*s > h)",
        "trap_chip": "3 h vs 1 s → wrong *ihu",
        "rule_chip": "Distinct from FIRE (f,f,h,h); *s > h beats h > s",
        "caption": "Three sisters innovated *s > h while Samoan preserved s.",
    },
    "f_initial": {
        "vector": "(f, f, f, h)",
        "proto": "*f",
        "label": "Unconditional Lenition (*f > h in Hawaiian)",
        "trap_chip": "Right by luck on HOUSE only",
        "rule_chip": "Links directly to FIRE (f,f,h,h) under vowel conditioning",
        "caption": "Tongan, Samoan, and Maori keep f; Hawaiian shifts *f > h.",
    },
    "f_before_i": {
        "vector": "(f, f, h, h)",
        "proto": "*f / _ {i, o, u}",
        "label": "Conditioned Split in Maori (*f > h / _{i,o,u})",
        "trap_chip": "2-vs-2 tie leaves majority stuck",
        "rule_chip": "Maori splits *f before {i,o,u}; merges with HOUSE as *f",
        "caption": "Complementary vowel contexts unite HOUSE and FIRE into single *f.",
    },
    "k_glottal": {
        "vector": "(k, ʔ, k, ʔ)",
        "proto": "*k",
        "label": "Velar Debuccalization (*k > ʔ)",
        "trap_chip": "Exact 2-vs-2 coin flip",
        "rule_chip": "Natural *k > ʔ lenition beats spontaneous ʔ > k",
        "caption": "Samoan and Hawaiian independently weaken velar *k to glottal ʔ.",
    },
    "t_shift": {
        "vector": "(t, t, t, k)",
        "proto": "*t",
        "label": "Drag-Chain Shift (*t > k in Hawaiian)",
        "trap_chip": "Mistakes Hawaiian final k for *k",
        "rule_chip": "Slot-3 (t,t,t,k) stays distinct from slot-1 (k,ʔ,k,ʔ)",
        "caption": "After *k > ʔ emptied velar slot, Hawaiian shifted *t > k.",
    },
    "l_medial": {
        "vector": "(l, l, r, l)",
        "proto": "*l",
        "label": "Lateral Retention (*l > r in Maori)",
        "trap_chip": "Cannot separate *l from *r",
        "rule_chip": "Contrasts cleanly with HEAR onset vector (n,l,r,l) → *r",
        "caption": "Only Maori taps *l > r; three sisters retain lateral l.",
    },
    "r_liquid": {
        "vector": "(n, l, r, l)",
        "proto": "*r",
        "label": "Rhotic Merger (*r > l / n)",
        "trap_chip": "Majority votes *l (2/4)",
        "rule_chip": "Tongan n + Samoan l + Maori r + Hawaiian l → *r",
        "caption": "Separate column signature recovers *roŋo—an iconic clue for Scene 05.",
    },
    "ng_nasal": {
        "vector": "(ŋ, ŋ, ŋ, n)",
        "proto": "*ŋ",
        "label": "Velar Nasal Fronting (*ŋ > n)",
        "trap_chip": "Hawaiian n hides velar *ŋ",
        "rule_chip": "3/4 retain velar ŋ while Hawaiian fronts *ŋ > n",
        "caption": "Hawaiian shifts *ŋ > n everywhere (lono < *roŋo).",
    },
    "prefix_seam": {
        "vector": "(fe+, faʔa+, Ø, hoʔo+)",
        "proto": "Ø (affix)",
        "label": "Causative Prefix Seam (+ Boundary)",
        "trap_chip": "Affixes misalign stem columns",
        "rule_chip": "Strip tokens left of + before aligning stem",
        "caption": "Peeling uneven causative prefixes aligns all four stems cleanly.",
    },
}

# 4A/4B. Harness tools data (exact repository names & verified payloads)
_HARNESS_TOOLS: dict[str, dict[str, Any]] = {
    "summarize_correspondences": {
        "step": "01",
        "title": "summarize_correspondences",
        "role": "Exact Conditioning Screener",
        "in_label": "Aligned Daughter Columns",
        "in_chips": ["(k, tʃ, k) × 3 / _{i,e}", "(k, k, k) × 2 / _{a,u}"],
        "op_label": "Fisher Exact (α = 0.05) × 19 IPA Classes",
        "out_label": "Verified IDs + Split Signal",
        "out_chips": ["csp-8a1f vs csp-4b2c", "$FRONT_VOWEL", "p = 0.0476 ✓"],
        "caption": "Computes deterministic support counts and exact p-values so splits never go missed.",
    },
    "get_alignments": {
        "step": "02",
        "title": "get_alignments & segment_morphemes",
        "role": "Column & Morpheme Seam Overlay",
        "in_label": "Mismatched Affix Word",
        "in_chips": ["Lang A: m-piki", "Lang B: fitʃi", "Lang C: piki"],
        "op_label": "Immutable seg-* / aln-* Overlay",
        "out_label": "Aligned Root + Peripheral Seam",
        "out_chips": ["[m][-] prefix (seg-91d4a)", "[p, f, p] root col", "[i, i, i]"],
        "caption": "Inspects column alignments and isolates uneven affixes via auditable overlay handles.",
    },
    "polarize": {
        "step": "03",
        "title": "polarize",
        "role": "Scoped Outgroup Witness Lookup",
        "in_label": "Ambiguous Internal Tuple",
        "in_chips": ["marquesic + tahitic", "vector: (h, h)", "3 cols matched"],
        "op_label": "Read Permitted Outgroups Only",
        "out_label": "Witness Counts (No Auto-Vote)",
        "out_chips": ["Samoan: s", "Tongan: h", "Model must justify polarity"],
        "caption": "Fetches safe outgroup reflexes within tree scope without deciding directionality automatically.",
    },
    "test_proto_assembly": {
        "step": "04",
        "title": "test_proto_assembly",
        "role": "Dry-Run Compiler & >5% Residue Guard",
        "in_label": "Proposed P2-Slim Rules",
        "in_chips": ["csu-02 → *k / _{i,e}", "csu-03 → *k (Elsewhere)"],
        "op_label": "Compile Lexicon + Check <= 5% Guard",
        "out_label": "Immutable hyp-* Snapshot",
        "out_chips": ["hyp-7f3a91c2", "Unaccounted: 0.0% ≤ 5%", "commit_ready: true ✓"],
        "caption": "Compiles every cognate set dry-run and blocks >5% unaccounted columns before commit.",
    },
    "commit_reconstruction": {
        "step": "05",
        "title": "commit_reconstruction",
        "role": "Verified Node Commit & Beam Seal",
        "in_label": "Verified hyp-* Digest",
        "in_chips": ["hyp-7f3a91c2", "commit_ready == true"],
        "op_label": "Digest Parity + LogSumExp Normalize",
        "out_label": "Sealed Parent Beam (ln p ≤ 0)",
        "out_chips": ["node: internal_n1", "6 beam cands", "max ln p = 0.0 ✓"],
        "caption": "Rejects unverified guesses and seals normalized top-k candidate beams upward.",
    },
}

# 4B. Interactive Rule-Assembly Sandbox (5 blind items modeled on R04/R06 DSL)
_ASSEMBLY_WORDS: tuple[dict[str, Any], ...] = (
    {
        "id": "w01",
        "gloss": "WATER",
        "lang_a": [{"t": "p"}, {"t": "i"}, {"t": "k", "k": "slot"}, {"t": "a", "k": "ctx_back"}],
        "lang_b": [{"t": "f"}, {"t": "i"}, {"t": "k", "k": "slot"}, {"t": "a", "k": "ctx_back"}],
        "lang_c": [{"t": "p"}, {"t": "i"}, {"t": "k", "k": "slot"}, {"t": "a", "k": "ctx_back"}],
    },
    {
        "id": "w02",
        "gloss": "ASH",
        "lang_a": [{"t": "k", "k": "slot"}, {"t": "i", "k": "ctx_front"}, {"t": "m"}, {"t": "u"}],
        "lang_b": [{"t": "tʃ", "k": "slot_shift"}, {"t": "i", "k": "ctx_front"}, {"t": "m"}, {"t": "u"}],
        "lang_c": [{"t": "k", "k": "slot"}, {"t": "i", "k": "ctx_front"}, {"t": "m"}, {"t": "u"}],
    },
    {
        "id": "w03",
        "gloss": "LEAF",
        "lang_a": [{"t": "k", "k": "slot"}, {"t": "e", "k": "ctx_front"}, {"t": "l"}, {"t": "a"}],
        "lang_b": [{"t": "tʃ", "k": "slot_shift"}, {"t": "e", "k": "ctx_front"}, {"t": "l"}, {"t": "a"}],
        "lang_c": [{"t": "k", "k": "slot"}, {"t": "e", "k": "ctx_front"}, {"t": "r"}, {"t": "a"}],
    },
    {
        "id": "w04",
        "gloss": "STONE",
        "lang_a": [{"t": "k", "k": "slot"}, {"t": "a", "k": "ctx_back"}, {"t": "p"}, {"t": "u"}],
        "lang_b": [{"t": "k", "k": "slot"}, {"t": "a", "k": "ctx_back"}, {"t": "f"}, {"t": "u"}],
        "lang_c": [{"t": "k", "k": "slot"}, {"t": "a", "k": "ctx_back"}, {"t": "p"}, {"t": "u"}],
    },
    {
        "id": "w05",
        "gloss": "HEAR",
        "lang_a": [{"t": "m-", "k": "prefix"}, {"t": "p"}, {"t": "i"}, {"t": "k", "k": "slot"}, {"t": "i", "k": "ctx_front"}],
        "lang_b": [{"t": "f"}, {"t": "i"}, {"t": "tʃ", "k": "slot_shift"}, {"t": "i", "k": "ctx_front"}],
        "lang_c": [{"t": "p"}, {"t": "i"}, {"t": "k", "k": "slot"}, {"t": "i", "k": "ctx_front"}],
    },
)

_ASSEMBLY_MODES: dict[str, dict[str, Any]] = {
    "conditioned": {
        "label": "1. Conditioned: *k > tʃ / _{i,e}",
        "badge": "COMMIT READY",
        "badge_tone": "success",
        "reg_pct": 100,
        "reg_text": "100% Rule-Bound",
        "unacc_pct": 0,
        "unacc_text": "0.0% (0/22)",
        "vowel_flag": "0 Hallucinated · P3 m- 0.50/0.50",
        "vowel_tone": "ok",
        "summary": "Strict Elsewhere + P2-Slim front-vowel split compiles all 5 words cleanly.",
        "rules": [
            "csp-01: (p,f,p)→*p",
            "csu-02: (k,tʃ,k)→*k / _{i,e} [p=0.048]",
            "csu-03: (k,k,k)→*k [Elsewhere]",
            "csu-04: (l,l,r)→*l",
            "pspan-05: (m-,Ø,Ø)→P3 [0.50/0.50]",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "0.00", "flag": "✓", "ok": True},
            {"id": "w02", "top1": "*k i m u", "lnp": "0.00", "flag": "✓ / _i", "ok": True},
            {"id": "w03", "top1": "*k e l a", "lnp": "0.00", "flag": "✓ / _e", "ok": True},
            {"id": "w04", "top1": "*k a p u", "lnp": "0.00", "flag": "✓ Elsewhere", "ok": True},
            {"id": "w05", "top1": "*p i k i", "lnp": "-0.69", "flag": "P3 tie: *m-piki (-0.69)", "ok": True},
        ],
    },
    "unconditioned_drop": {
        "label": "2. Unconditioned *k (Omit _{i,e})",
        "badge": "BLOCKED >5% GUARD",
        "badge_tone": "error",
        "reg_pct": 86,
        "reg_text": "86% (3 cols dropped)",
        "unacc_pct": 100,
        "unacc_text": "13.6% (3/22) > 5%!",
        "vowel_flag": "3 k-slots dropped (residue guard tripped)",
        "vowel_tone": "bad",
        "summary": "Omitting the front-vowel context drops 3 columns and trips the >5% commit guard.",
        "rules": [
            "csp-01: (p,f,p)→*p",
            "csu-02: (k,tʃ,k)→DROPPED",
            "csu-03: (k,k,k)→*k",
            "csu-04: (l,l,r)→*l",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "0.00", "flag": "✓", "ok": True},
            {"id": "w02", "top1": "*i m u", "lnp": "-1.39", "flag": "✗ Dropped k", "ok": False},
            {"id": "w03", "top1": "*e l a", "lnp": "-1.39", "flag": "✗ Dropped k", "ok": False},
            {"id": "w04", "top1": "*k a p u", "lnp": "0.00", "flag": "✓", "ok": True},
            {"id": "w05", "top1": "*p i i", "lnp": "-2.08", "flag": "✗ Dropped k", "ok": False},
        ],
    },
    "flipped": {
        "label": "3. Reversed *tʃ > k",
        "badge": "AUDITABLE ERROR",
        "badge_tone": "warning",
        "reg_pct": 100,
        "reg_text": "100% Regular (Wrong Law)",
        "unacc_pct": 0,
        "unacc_text": "0.0% (0/22)",
        "vowel_flag": "0 Hallucinated · Fault isolated to csu-02",
        "vowel_tone": "warn",
        "summary": "Regularity lock makes every matching word emit *tʃ, isolating the bad rule instantly.",
        "rules": [
            "csp-01: (p,f,p)→*p",
            "csu-02: (k,tʃ,k)→*tʃ / _{i,e} [REVERSED]",
            "csu-03: (k,k,k)→*k",
            "csu-04: (l,l,r)→*l",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "0.00", "flag": "✓", "ok": True},
            {"id": "w02", "top1": "*tʃ i m u", "lnp": "0.00", "flag": "⚠ From csu-02", "ok": False},
            {"id": "w03", "top1": "*tʃ e l a", "lnp": "0.00", "flag": "⚠ From csu-02", "ok": False},
            {"id": "w04", "top1": "*k a p u", "lnp": "0.00", "flag": "✓", "ok": True},
            {"id": "w05", "top1": "*p i tʃ i", "lnp": "-0.69", "flag": "⚠ From csu-02", "ok": False},
        ],
    },
    "naked": {
        "label": "4. Naked LLM Word Guess",
        "badge": "BLACK-BOX RISK",
        "badge_tone": "error",
        "reg_pct": 0,
        "reg_text": "0% (No rules)",
        "unacc_pct": 100,
        "unacc_text": "Unmeasured",
        "vowel_flag": "Clashes w02/w03 + copies ungrounded m-",
        "vowel_tone": "bad",
        "summary": "Without rule compilation, the LLM flips *tʃ vs *k across identical vowels.",
        "rules": [
            "No rules committed (free-text word prediction)",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "n/a", "flag": "✓", "ok": True},
            {"id": "w02", "top1": "*tʃ i m u", "lnp": "n/a", "flag": "✗ Clashes w03", "ok": False},
            {"id": "w03", "top1": "*k e l a", "lnp": "n/a", "flag": "✗ Clashes w02", "ok": False},
            {"id": "w04", "top1": "*k a p u", "lnp": "n/a", "flag": "✓", "ok": True},
            {"id": "w05", "top1": "*m p i k i", "lnp": "n/a", "flag": "✗ Keeps affix", "ok": False},
        ],
    },
}

# 4C. Bottom-up tree traversal stages (modeled on Polynesian benchmark tree)
_TREE_STAGES: dict[str, dict[str, Any]] = {
    "stage1": {
        "label": "1. Tips → Lower Clades (k=3)",
        "active_nodes": ["marquesic", "tahitic"],
        "children": ["Hawaiian", "NorthMarquesan", "Maori", "Tahitian"],
        "outgroups": ["Samoan", "Tongan", "Niuean"],
        "headline": "Lower clades emit normalized top-3 beams",
        "detail": "Each clade runs in a fresh session seeing only its leaves and scoped outgroups.",
        "beam": [
            {"cand": "*l o ŋ o", "prob": "0.68", "pct": 68, "lnp": "-0.39"},
            {"cand": "*r o ŋ o", "prob": "0.27", "pct": 27, "lnp": "-1.31"},
            {"cand": "*ʔ o n o", "prob": "0.05", "pct": 5, "lnp": "-3.00"},
        ],
        "scope_chips": [
            "0 shared chat turns",
            "Child beam cap k = 3",
            "Node-local IDs only",
        ],
    },
    "stage2": {
        "label": "2. Mid-Clade + Outgroup polarize",
        "active_nodes": ["central_eastern"],
        "children": ["marquesic", "tahitic"],
        "outgroups": ["Samoan", "Tongan", "Niuean"],
        "headline": "Mid-clade combines child beams + polarize",
        "detail": "Reads stripped top-3 child beams and queries polarize on Samoan and Tongic outgroups.",
        "beam": [
            {"cand": "*r o ŋ o", "prob": "0.74", "pct": 74, "lnp": "-0.30"},
            {"cand": "*l o ŋ o", "prob": "0.24", "pct": 24, "lnp": "-1.43"},
            {"cand": "*ʔ o n o", "prob": "0.02", "pct": 2, "lnp": "-3.91"},
        ],
        "scope_chips": [
            "set_id stripped upward",
            "Outgroup polarize lookup",
            "Root remains hidden",
        ],
    },
    "stage3": {
        "label": "3. Child Beams → Proto-Root",
        "active_nodes": ["proto_polynesian"],
        "children": ["tongic", "nuclear_polynesian"],
        "outgroups": [],
        "headline": "Binary root resolves single-branch affixes via P3",
        "detail": "With zero outgroups left, P3 cladistic_tie splits unresolved affixes 0.50 / 0.50 (stem rank 1).",
        "beam": [
            {"cand": "*r o ŋ o", "prob": "0.50", "pct": 50, "lnp": "-0.69"},
            {"cand": "*f e + r o ŋ o", "prob": "0.50", "pct": 50, "lnp": "-0.69"},
        ],
        "scope_chips": [
            "LogSumExp ln(p) ≤ 0",
            "0/1,803 positive scores",
            "Stem-first tie-break",
        ],
    },
}

# 5. B10b Leakage Exhibits & Confidence Calibration Data
_B10B_EXHIBITS: dict[str, dict[str, str]] = {
    "ppn_longo": {
        "pill": "PPn *loŋo Leak",
        "scope": "Polynesian · marquesic · Concept 1408 HEAR",
        "defect_tag": "Memorized Textbook Form (Clashes with Gold *roŋo)",
        "input_box": "Hawaiian ho'o+lono · N. Marquesan 'ono · Dataset target: *roŋo",
        "leaked_box": "\"root lono aligns with N. Marquesan 'ono (PPn *loŋo)\"",
        "caption": "LLM recited textbook PPn *loŋo from pretraining—contradicting the benchmark's own *roŋo target.",
    },
    "ethnonyms": {
        "pill": "Atsi (Zaiwa) Names",
        "scope": "Burmish · maruic · 34.6% Leakage Family",
        "defect_tag": "Unprovided Glottonym Lookup (47 / 136 Claims)",
        "input_box": "JSON node labels only: Atsi, Bola, Lashi, Maru",
        "leaked_box": "\"Atsi (Zaiwa), Bola, Lashi (Leqi), Maru (Langsu)\" + Tone 1/2",
        "caption": "47 of 136 Burmish claims (34.6%) injected parenthetical names absent from input.",
    },
    "contact": {
        "pill": "Tongan Loan History",
        "scope": "Polynesian · futunic / nuclear_pn · 7 Hard Defects",
        "defect_tag": "External Borrowing History Absent From Input",
        "input_box": "Wordlists only · Unanimous Tongic h reflexes in outgroup",
        "leaked_box": "\"East Uvea borrowed nima from Tongan\" / overrides Tongic h → *s",
        "caption": "Recited external Tongan contact history and triggered 7 unanimous_outgroup_contradiction defects.",
    },
    "marquesic_defects": {
        "pill": "Uninspected Outgroups",
        "scope": "Polynesian · marquesic · Concepts 763, 1203, 628, 1217",
        "defect_tag": "4 uninspected_outgroup_citation Hard Defects",
        "input_box": "concept_outgroup_forms_seen == False (polarize never called)",
        "leaked_box": "Cites unseen Maori, Tahitian, Samoan & \"PPn *matua\" from memory",
        "caption": "Fabricated uninspected outgroup citations from memory across four concepts.",
    },
}

_CONFIDENCE_COMPARISON: dict[str, dict[str, Any]] = {
    "b10b_vs_r04": {
        "label": "Real B10b vs. Blind R04 (gemini-3.8-flash)",
        "caption": "Real B10b (N=1,640) jams 100% ≥0.90; blind R04 (N=57) separates unresolved ties at 0.50.",
        "series_b_name": "Blind R04 (gemini-3.8-flash, N=57)",
        "bins": [
            {"bin": "0.50", "real_pct": 0.0, "synth_pct": 7.0},
            {"bin": "0.65–0.70", "real_pct": 0.0, "synth_pct": 0.0},
            {"bin": "0.85–0.90", "real_pct": 4.6, "synth_pct": 33.3},
            {"bin": "0.95", "real_pct": 28.8, "synth_pct": 0.0},
            {"bin": "1.00", "real_pct": 66.5, "synth_pct": 59.6},
        ],
        "footnote": "R03 Stage A (N=10): 70% at 0.70, 30% at 0.90.",
    },
    "b10b_vs_r04b": {
        "label": "Real B10b vs. Blind R04b (qwen3.8-27b)",
        "caption": "Blind R04b (N=57) grades uncertainty smoothly across 0.50, 0.65–0.70, and 0.85–0.90.",
        "series_b_name": "Blind R04b (qwen3.8-27b, N=57)",
        "bins": [
            {"bin": "0.50", "real_pct": 0.0, "synth_pct": 7.0},
            {"bin": "0.65–0.70", "real_pct": 0.0, "synth_pct": 29.8},
            {"bin": "0.85–0.90", "real_pct": 4.6, "synth_pct": 63.2},
            {"bin": "0.95", "real_pct": 28.8, "synth_pct": 0.0},
            {"bin": "1.00", "real_pct": 66.5, "synth_pct": 0.0},
        ],
        "footnote": "R04b exact (N=57): 4@0.50 · 17@0.65–0.70 · 36@0.85–0.90 · 0@1.00.",
    },
}


# ---------------------------------------------------------------------------
# HTML Builders
# ---------------------------------------------------------------------------


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _render_ch1_tree_svg() -> str:
    """Visual 1A: Crisp SVG mini-tree divergence diagram for *isu ('NOSE')."""
    return """
    <figure class="wt1-figure wt1-reveal">
      <div class="wt1-card-head wt1-fig-head">
        <h3 class="wt1-card-title">Why 3-vs-1 Majority Voting Gets *isu ("NOSE") Backwards</h3>
      </div>
      <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Divergence tree of Proto-Polynesian *isu">
        <svg viewBox="0 0 560 222" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch1-tree-title">
          <title id="wt1-ch1-tree-title">*isu splits into conservative Samoan isu and three innovating daughters ihu</title>

          <!-- Tree branches -->
          <path d="M 106 88 H 168 V 36 H 296" class="wt1-svg-line-ok" fill="none" />
          <path d="M 168 88 V 136 H 214" class="wt1-svg-line-bad" fill="none" />
          <path d="M 214 136 V 92 H 296" class="wt1-svg-line-bad" fill="none" />
          <path d="M 214 136 H 296" class="wt1-svg-line-bad" fill="none" />
          <path d="M 214 136 V 178 H 296" class="wt1-svg-line-bad" fill="none" />

          <!-- Root Node -->
          <rect x="12" y="64" width="96" height="48" rx="8" class="wt1-svg-box-focus" />
          <text x="60" y="85" text-anchor="middle" font-size="14" font-weight="700" class="wt1-svg-primary wt1-svg-mono">*i s u</text>
          <text x="60" y="103" text-anchor="middle" font-size="12" class="wt1-svg-muted">"NOSE"</text>

          <!-- Shared Innovation Pill on Internal Branch -->
          <rect x="126" y="118" width="84" height="26" rx="13" class="wt1-svg-box-bad" />
          <text x="168" y="135" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-bad wt1-svg-mono">*s &gt; h</text>

          <!-- Samoan (Conservative) -->
          <rect x="298" y="20" width="120" height="32" rx="6" class="wt1-svg-box-ok" />
          <text x="358" y="40" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">Samoan <tspan class="wt1-svg-ok wt1-svg-mono">i [s] u</tspan></text>

          <!-- 3 Innovating Daughters -->
          <rect x="298" y="76" width="120" height="32" rx="6" class="wt1-svg-box-bad" />
          <text x="358" y="96" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">Tongan <tspan class="wt1-svg-bad wt1-svg-mono">i [h] u</tspan></text>

          <rect x="298" y="120" width="120" height="32" rx="6" class="wt1-svg-box-bad" />
          <text x="358" y="140" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">Maori <tspan class="wt1-svg-bad wt1-svg-mono">i [h] u</tspan></text>

          <rect x="298" y="162" width="120" height="32" rx="6" class="wt1-svg-box-bad" />
          <text x="358" y="182" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">Hawaiian <tspan class="wt1-svg-bad wt1-svg-mono">i [h] u</tspan></text>

          <!-- Verdict Boxes on Right -->
          <rect x="430" y="22" width="122" height="66" rx="8" class="wt1-svg-box-ok" />
          <text x="491" y="42" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-ok">1 Innovation ✓</text>
          <text x="491" y="60" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">*s &gt; h → *isu</text>
          <text x="491" y="77" text-anchor="middle" font-size="12" class="wt1-svg-muted">Natural lenition</text>

          <rect x="430" y="114" width="122" height="78" rx="8" class="wt1-svg-box-bad" />
          <text x="491" y="135" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-bad">Majority Vote ✗</text>
          <text x="491" y="153" text-anchor="middle" font-size="12" class="wt1-svg-fg">3 h vs 1 s</text>
          <text x="491" y="170" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-bad wt1-svg-mono">→ *ihu (wrong!)</text>
        </svg>
      </div>
      <figcaption class="wt1-figcaption">
        <strong>Figure 1.1</strong> — Three daughters share one <span class="font-mono">*s &gt; h</span> innovation, outvoting conservative Samoan <span class="font-mono">isu</span> under surface counting.
      </figcaption>
    </figure>
    """


def _render_ch1_table() -> str:
    daughters = ("Tongan", "Samoan", "Maori", "Hawaiian")
    header_cells = (
        '<th scope="col" class="wt1-th-sticky">Concept</th>'
        + "".join(f'<th scope="col">{_esc(d)}</th>' for d in daughters)
        + '<th scope="col" id="wt1-ch1-proto-col">Naive Majority Guess</th>'
    )

    body_rows = []
    for row in _POLY_MINI_ROWS:
        cells = [
            (
                f'<th scope="row" class="wt1-th-sticky">'
                f'<span class="wt1-gloss">{_esc(row["gloss"])}</span>'
                f'<span class="wt1-cid">#{_esc(row["concept_id"])}</span>'
                f"</th>"
            )
        ]
        for d in daughters:
            seg_html = []
            for item in row["forms"][d]:
                tok = item["tok"]
                corr = item["corr"]
                if corr:
                    cls = "wt1-seg-btn wt1-seg-prefix" if item.get("is_prefix") else "wt1-seg-btn"
                    seg_html.append(
                        f'<button type="button" class="{cls}" data-wt1-corr="{_esc(corr)}" '
                        f'aria-pressed="false" title="Inspect {_esc(tok)}">{_esc(tok)}</button>'
                    )
                else:
                    seg_html.append(f'<span class="wt1-seg-vowel">{_esc(tok)}</span>')
            cells.append(f'<td><div class="wt1-seg-row">{"".join(seg_html)}</div></td>')

        verdict = row["majority_verdict"]
        verdict_cls = (
            "wt1-proto-ok"
            if verdict == "ok_coincidental"
            else ("wt1-proto-tie" if verdict == "tie" else "wt1-proto-bad")
        )
        cells.append(
            f'<td class="wt1-proto-cell" data-wt1-concept="{_esc(row["concept_id"])}">'
            f'<span class="wt1-proto-chip {verdict_cls}">{_esc(row["majority_guess"])}</span>'
            f'<span class="wt1-proto-note">{_esc(row["majority_tag"])}</span>'
            f"</td>"
        )
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    corr_pills = []
    for key, info in _POLY_CORRESPONDENCES.items():
        active = "true" if key == "s_debucc" else "false"
        corr_pills.append(
            f'<button type="button" class="wt1-pill-btn" data-wt1-corr="{_esc(key)}" '
            f'aria-pressed="{active}">'
            f'<span class="font-mono">{_esc(info["vector"])}</span> '
            f'<span class="wt1-pill-arrow">&#8594;</span> '
            f'<span class="font-mono font-bold">{_esc(info["proto"])}</span>'
            f"</button>"
        )

    init_corr = _POLY_CORRESPONDENCES["s_debucc"]
    return f"""
    <div class="wt1-card space-y-3">
      <div class="wt1-card-head">
        <div>
          <h3 class="wt1-card-title">5-Word Polynesian Alignment Board</h3>
          <div class="wt1-card-sub">
            Real data (<span class="font-mono">polynesian.json</span>). Toggle modes or tap any consonant or vector pill.
          </div>
        </div>
        <div class="wt1-seg-toggle" role="group" aria-label="Reconstruction mode">
          <button type="button" class="wt1-toggle-btn" data-wt1-ch1-mode="majority" aria-pressed="true">
            Naive Majority
          </button>
          <button type="button" class="wt1-toggle-btn" data-wt1-ch1-mode="comparative" aria-pressed="false">
            Comparative Correspondences
          </button>
        </div>
      </div>

      <div class="wt1-table-wrap" tabindex="0" role="region" aria-label="Five-word Polynesian alignment table">
        <table class="wt1-table" id="wt1-ch1-table">
          <thead><tr>{header_cells}</tr></thead>
          <tbody>{"".join(body_rows)}</tbody>
        </table>
      </div>

      <div class="wt1-pill-strip" role="group" aria-label="Correspondence classes">
        {"".join(corr_pills)}
      </div>

      <div id="wt1-ch1-inspector" class="wt1-callout space-y-2" aria-live="polite">
        <div class="wt1-callout-head">
          <span class="wt1-badge wt1-badge-primary font-mono" id="wt1-ch1-corr-vec">{_esc(init_corr["vector"])} &#8594; {_esc(init_corr["proto"])}</span>
          <strong class="text-sm" id="wt1-ch1-corr-label">{_esc(init_corr["label"])}</strong>
        </div>
        <div class="wt1-chip-pair">
          <div class="wt1-status-chip wt1-chip-bad">
            <span class="wt1-chip-k">Majority Trap</span>
            <span class="wt1-chip-v" id="wt1-ch1-trap">{_esc(init_corr["trap_chip"])}</span>
          </div>
          <div class="wt1-status-chip wt1-chip-ok">
            <span class="wt1-chip-k">Comparative Law</span>
            <span class="wt1-chip-v" id="wt1-ch1-rule">{_esc(init_corr["rule_chip"])}</span>
          </div>
        </div>
        <div class="text-xs wt1-muted" id="wt1-ch1-corr-body">{_esc(init_corr["caption"])}</div>
      </div>

      <div class="wt1-wink">
        Recognize Polynesian? Hold that thought for Scene 05.
      </div>
    </div>
    """


def _render_ch1() -> str:
    return f"""
    <article id="wt1-ch1" data-wt-chapter="wt1-ch1" class="wt-chapter wt1-chapter space-y-4">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 01</span>
        <h2 class="wt1-ch-title">The Comparative Method: Regularity Beats Surface Similarity</h2>
      </header>

      <p class="wt1-prose-p">
        Sound change rewrites entire environments across a language, leaving systematic correspondences across sister tongues.
        Naive string voting fails whenever innovating daughters outnumber a conservative sister.
      </p>

      {_render_ch1_tree_svg()}
      {_render_ch1_table()}
    </article>
    """


def _render_ch2() -> str:
    puzzle_strip = """
    <div class="wt1-card space-y-3 wt1-reveal">
      <h3 class="wt1-card-title">Four Coupled Reconstruction Puzzles</h3>
      <div class="wt1-grid-4">
        <!-- Puzzle 1: Alignment Shift -->
        <figure class="wt1-mini-fig">
          <svg viewBox="0 0 220 124" class="wt1-svg" role="img" aria-label="Alignment shift caused by causative prefix">
            <text x="10" y="18" font-size="12" font-weight="700" class="wt1-svg-primary">1. Alignment Shift</text>
            <rect x="10" y="30" width="38" height="24" rx="4" class="wt1-svg-box-ok" />
            <text x="29" y="46" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">f</text>
            <rect x="52" y="30" width="38" height="24" rx="4" class="wt1-svg-box-muted" />
            <text x="71" y="46" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">a</text>
            <rect x="94" y="30" width="38" height="24" rx="4" class="wt1-svg-box-muted" />
            <text x="113" y="46" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">l</text>
            <rect x="136" y="30" width="38" height="24" rx="4" class="wt1-svg-box-muted" />
            <text x="155" y="46" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">e</text>

            <rect x="10" y="64" width="60" height="24" rx="4" class="wt1-svg-box-warn" />
            <text x="40" y="80" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-warn wt1-svg-mono">faʔa+</text>
            <line x1="74" y1="58" x2="74" y2="94" class="wt1-svg-line-warn" stroke-dasharray="3 2" />
            <rect x="78" y="64" width="30" height="24" rx="4" class="wt1-svg-box-focus" />
            <text x="93" y="80" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">l</text>
            <rect x="112" y="64" width="30" height="24" rx="4" class="wt1-svg-box-muted" />
            <text x="127" y="80" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">o</text>
            <rect x="146" y="64" width="30" height="24" rx="4" class="wt1-svg-box-muted" />
            <text x="161" y="80" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">ŋ</text>
            <rect x="180" y="64" width="30" height="24" rx="4" class="wt1-svg-box-muted" />
            <text x="195" y="80" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">o</text>
            <text x="10" y="112" font-size="12" class="wt1-svg-muted">Strip affixes before align</text>
          </svg>
        </figure>

        <!-- Puzzle 2: Conditioned Split -->
        <figure class="wt1-mini-fig">
          <svg viewBox="0 0 220 124" class="wt1-svg" role="img" aria-label="Conditioned phonological split">
            <text x="10" y="18" font-size="12" font-weight="700" class="wt1-svg-primary">2. Conditioned Split</text>
            <rect x="10" y="48" width="44" height="32" rx="6" class="wt1-svg-box-focus" />
            <text x="32" y="69" text-anchor="middle" font-size="14" font-weight="700" class="wt1-svg-primary wt1-svg-mono">*f</text>

            <path d="M 56 58 L 96 40" class="wt1-svg-line-primary" fill="none" />
            <path d="M 56 70 L 96 86" class="wt1-svg-line-muted" fill="none" />

            <rect x="98" y="26" width="112" height="26" rx="5" class="wt1-svg-box-focus" />
            <text x="154" y="43" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">h / _{i,o,u}</text>

            <rect x="98" y="72" width="112" height="26" rx="5" class="wt1-svg-box-muted" />
            <text x="154" y="89" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">f / elsewhere</text>
            <text x="10" y="114" font-size="12" class="wt1-svg-muted">Context may erode later</text>
          </svg>
        </figure>

        <!-- Puzzle 3: Chain Shift -->
        <figure class="wt1-mini-fig">
          <svg viewBox="0 0 220 124" class="wt1-svg" role="img" aria-label="Drag chain shift from *k to glottal and *t to k">
            <text x="10" y="18" font-size="12" font-weight="700" class="wt1-svg-primary">3. Chain Shift</text>
            <rect x="14" y="32" width="46" height="26" rx="5" class="wt1-svg-box-latent" />
            <text x="37" y="49" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*k</text>
            <text x="86" y="49" text-anchor="middle" font-size="12" class="wt1-svg-primary wt1-svg-mono">──►</text>
            <rect x="112" y="32" width="46" height="26" rx="5" class="wt1-svg-box-obs" />
            <text x="135" y="49" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">ʔ</text>

            <rect x="14" y="68" width="46" height="26" rx="5" class="wt1-svg-box-latent" />
            <text x="37" y="85" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*t</text>
            <text x="86" y="85" text-anchor="middle" font-size="12" class="wt1-svg-warn wt1-svg-mono">──►</text>
            <rect x="112" y="68" width="46" height="26" rx="5" class="wt1-svg-box-warn" />
            <text x="135" y="85" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-warn wt1-svg-mono">k</text>
            <text x="168" y="85" font-size="12" font-weight="700" class="wt1-svg-warn">!= *k</text>
            <text x="10" y="114" font-size="12" class="wt1-svg-muted">Empty velar slot pulls *t</text>
          </svg>
        </figure>

        <!-- Puzzle 4: Merger Funnel -->
        <figure class="wt1-mini-fig">
          <svg viewBox="0 0 220 124" class="wt1-svg" role="img" aria-label="Many-to-one phonological merger">
            <text x="10" y="18" font-size="12" font-weight="700" class="wt1-svg-primary">4. Merger Funnel</text>
            <rect x="14" y="30" width="46" height="26" rx="5" class="wt1-svg-box-latent" />
            <text x="37" y="47" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*l</text>
            <rect x="14" y="68" width="46" height="26" rx="5" class="wt1-svg-box-latent" />
            <text x="37" y="85" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*r</text>

            <path d="M 64 43 L 116 60" class="wt1-svg-line-primary" fill="none" />
            <path d="M 64 81 L 116 64" class="wt1-svg-line-primary" fill="none" />

            <rect x="120" y="46" width="52" height="32" rx="6" class="wt1-svg-box-obs-focus" />
            <text x="146" y="67" text-anchor="middle" font-size="14" font-weight="700" class="wt1-svg-primary wt1-svg-mono">l</text>
            <text x="182" y="67" font-size="13" font-weight="700" class="wt1-svg-bad">?</text>
            <text x="10" y="114" font-size="12" class="wt1-svg-muted">Collapses contrast on leaf</text>
          </svg>
        </figure>
      </div>
    </div>
    """

    seq2seq_svg = """
    <figure class="wt1-figure wt1-reveal">
      <h3 class="wt1-card-title mb-2">Supervised Neural Seq2Seq Training Loop</h3>
      <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Supervised neural seq2seq training diagram">
        <svg viewBox="0 0 560 176" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch2b-svg-title">
          <title id="wt1-ch2b-svg-title">Neural Seq2Seq trained on hundreds of human-reconstructed gold proto-words</title>
          <defs>
            <marker id="wt1-arr-ch2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-primary" />
            </marker>
            <marker id="wt1-arr-ch2-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-ok" />
            </marker>
          </defs>

          <!-- Top Row -->
          <rect x="14" y="22" width="152" height="58" rx="8" class="wt1-svg-box-obs" />
          <text x="90" y="45" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">Daughter Reflexes</text>
          <text x="90" y="64" text-anchor="middle" font-size="12" class="wt1-svg-muted wt1-svg-mono">fale · fale · fare · hale</text>

          <line x1="168" y1="51" x2="202" y2="51" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-ch2)" />

          <rect x="206" y="18" width="154" height="66" rx="8" class="wt1-svg-box-focus" />
          <text x="283" y="42" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-primary">Neural Seq2Seq</text>
          <text x="283" y="60" text-anchor="middle" font-size="12" class="wt1-svg-fg wt1-svg-mono">P_θ(*proto | x₁..ₖ)</text>
          <text x="283" y="75" text-anchor="middle" font-size="12" class="wt1-svg-muted">Opaque weights θ</text>

          <line x1="362" y1="51" x2="396" y2="51" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-ch2)" />

          <rect x="400" y="22" width="146" height="58" rx="8" class="wt1-svg-box-muted" />
          <text x="473" y="45" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">Predicted *Proto</text>
          <text x="473" y="65" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-primary wt1-svg-mono">*f a l e</text>

          <!-- Gold Supervision Box & Loss Arrow -->
          <rect x="246" y="114" width="298" height="46" rx="8" class="wt1-svg-box-ok" />
          <text x="395" y="135" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-ok">Hundreds of Human-Solved Gold *Proto-Words</text>
          <text x="395" y="151" text-anchor="middle" font-size="12" class="wt1-svg-muted">80% training split from already-reconstructed family</text>

          <path d="M 473 82 V 110" class="wt1-svg-line-ok" fill="none" stroke-dasharray="4 3" />
          <path d="M 244 137 H 212 Q 190 137 190 112 V 76 H 202" class="wt1-svg-line-ok" fill="none" stroke-dasharray="4 3" marker-end="url(#wt1-arr-ch2-ok)" />
          <text x="112" y="132" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-ok">Cross-Entropy</text>
          <text x="112" y="149" text-anchor="middle" font-size="12" class="wt1-svg-muted">Loss updates θ</text>
        </svg>
      </div>
      <figcaption class="wt1-figcaption">
        <strong>Figure 2.1</strong> — High accuracy on held-out cognate sets, zero explicit sound laws, and requires pre-solved gold labels.
      </figcaption>
    </figure>
    """

    return f"""
    <article id="wt1-ch2" data-wt-chapter="wt1-ch2" class="wt-chapter wt1-chapter space-y-4">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 02</span>
        <h2 class="wt1-ch-title">Why Modeling It Is Hard &amp; Supervised Neural Models</h2>
      </header>

      <p class="wt1-prose-p">
        Reconstructing a proto-language requires untangling alignments, conditioned splits, morpheme seams, and mergers simultaneously.
        Supervised neural transducers perform well here—provided hundreds of solved proto-words already exist for training.
      </p>

      {puzzle_strip}
      {seq2seq_svg}
    </article>
    """


def _render_ch3() -> str:
    return """
    <article id="wt1-ch3" data-wt-chapter="wt1-ch3" class="wt-chapter wt1-chapter space-y-4">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 03</span>
        <h2 class="wt1-ch-title">The Supervised Catch-22: Circular When Solved</h2>
      </header>

      <p class="wt1-prose-p">
        Training on 80% of a family's proto-lexicon means human linguists have already solved that family.
        And cross-family transfer fails because the exact same surface sound descends from completely different ancestors in different lineages.
      </p>

      <!-- Visual 3A: Interactive Tree Toggle -->
      <div class="wt1-card space-y-3">
        <div class="wt1-card-head">
          <h3 class="wt1-card-title">Same Tree, Two Supervision Regimes</h3>
          <div class="wt1-seg-toggle" role="group" aria-label="Supervision regime toggle">
            <button type="button" class="wt1-toggle-btn" data-wt1-ch3-mode="supervised" aria-pressed="true">
              Within-Family 80% Gold
            </button>
            <button type="button" class="wt1-toggle-btn" data-wt1-ch3-mode="unsupervised" aria-pressed="false">
              True Unsupervised (0 Labels)
            </button>
          </div>
        </div>

        <div class="wt1-figure wt1-figure-compact">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Phylogenetic supervision state diagram">
            <svg id="wt1-ch3-tree-svg" viewBox="0 0 490 214" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch3-svg-title">
              <title id="wt1-ch3-svg-title">Same phylogenetic tree under 80% gold vs 0% gold frontier</title>
              <path d="M 86 115 H 152 V 62 H 224" class="wt1-svg-branch" />
              <path d="M 152 115 V 172 H 366" class="wt1-svg-branch" />
              <path d="M 224 62 V 36 H 366" class="wt1-svg-branch" />
              <path d="M 224 62 V 88 H 292" class="wt1-svg-branch" />
              <path d="M 292 88 V 72 H 366" class="wt1-svg-branch" />
              <path d="M 292 88 V 114 H 366" class="wt1-svg-branch" />
              <path d="M 152 172 V 150 H 366" class="wt1-svg-branch" />
              <path d="M 152 172 V 192 H 366" class="wt1-svg-branch" />

              <!-- Observed Leaf Tips -->
              <circle cx="366" cy="36" r="5.5" class="wt1-svg-dot-obs" />
              <text x="378" y="40" font-size="12" class="wt1-svg-fg">Maori</text>

              <circle cx="366" cy="72" r="5.5" class="wt1-svg-dot-obs" />
              <text x="378" y="76" font-size="12" class="wt1-svg-fg">Hawaiian</text>

              <circle cx="366" cy="114" r="5.5" class="wt1-svg-dot-obs" />
              <text x="378" y="118" font-size="12" class="wt1-svg-fg">N. Marquesan</text>

              <circle cx="366" cy="150" r="5.5" class="wt1-svg-dot-obs" />
              <text x="378" y="154" font-size="12" class="wt1-svg-fg">Samoan</text>

              <circle cx="366" cy="192" r="5.5" class="wt1-svg-dot-obs" />
              <text x="378" y="196" font-size="12" class="wt1-svg-fg">Tongan</text>

              <!-- Internal Nodes -->
              <circle id="wt1-ch3-n-marq" cx="292" cy="88" r="7" class="wt1-svg-dot-known" />
              <text x="284" y="106" text-anchor="end" font-size="12" class="wt1-svg-muted">Marquesic</text>

              <circle id="wt1-ch3-n-nuc" cx="224" cy="62" r="7" class="wt1-svg-dot-known" />
              <text x="216" y="48" text-anchor="end" font-size="12" class="wt1-svg-muted">Nuclear Pn</text>

              <circle id="wt1-ch3-n-tong" cx="152" cy="172" r="7" class="wt1-svg-dot-known" />
              <text x="144" y="192" text-anchor="end" font-size="12" class="wt1-svg-muted">Tongic</text>

              <circle id="wt1-ch3-n-root" cx="86" cy="115" r="9.5" class="wt1-svg-dot-known" />
              <text x="86" y="88" text-anchor="middle" font-size="12" font-weight="700" id="wt1-ch3-root-lbl" class="wt1-svg-ok">Gold Given — Circular!</text>
            </svg>
          </div>
        </div>

        <div id="wt1-ch3-status" class="wt1-callout space-y-2" aria-live="polite">
          <div class="wt1-callout-head">
            <span class="wt1-badge wt1-badge-warning" id="wt1-ch3-badge">CIRCULAR FOR DISCOVERY</span>
            <span class="wt1-telemetry-pill font-mono text-xs" id="wt1-ch3-formula">Train: 80% Gold (x, y*) → Test: 20%</span>
          </div>
          <div class="text-xs wt1-muted" id="wt1-ch3-desc">
            Hundreds of solved proto-words already exist before training begins.
          </div>
        </div>
      </div>

      <!-- Visual 3B: Many-to-One Convergence Fan (SVG) -->
      <figure class="wt1-figure wt1-reveal">
        <h3 class="wt1-card-title mb-2">Why Cross-Family Transfer Fails: Four Ancestors Into One Surface [ h ]</h3>
        <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Convergence fan of four proto-phonemes into h">
          <svg viewBox="0 0 560 228" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch3b-svg-title">
            <title id="wt1-ch3b-svg-title">Polynesian *f/*s, Japanese *p, Germanic *k, and Greek *s all become surface [h]</title>
            <defs>
              <marker id="wt1-arr-fan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-primary" />
              </marker>
              <marker id="wt1-arr-fan-bad" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-bad" />
              </marker>
            </defs>

            <!-- 4 Left Source Boxes -->
            <rect x="10" y="14" width="218" height="42" rx="7" class="wt1-svg-box-latent" />
            <text x="22" y="32" font-size="12" font-weight="700" class="wt1-svg-fg">Polynesian <tspan class="wt1-svg-primary wt1-svg-mono">*f, *s &gt; h</tspan></text>
            <text x="22" y="48" font-size="12" class="wt1-svg-muted wt1-svg-mono">hale &lt; *fale · ihu &lt; *isu</text>

            <rect x="10" y="66" width="218" height="42" rx="7" class="wt1-svg-box-latent" />
            <text x="22" y="84" font-size="12" font-weight="700" class="wt1-svg-fg">Japonic <tspan class="wt1-svg-primary wt1-svg-mono">*p &gt; ɸ &gt; h</tspan></text>
            <text x="22" y="100" font-size="12" class="wt1-svg-muted wt1-svg-mono">ha &lt; *pa (leaf / tooth)</text>

            <rect x="10" y="118" width="218" height="42" rx="7" class="wt1-svg-box-latent" />
            <text x="22" y="136" font-size="12" font-weight="700" class="wt1-svg-fg">Germanic <tspan class="wt1-svg-primary wt1-svg-mono">*k &gt; x &gt; h</tspan></text>
            <text x="22" y="152" font-size="12" class="wt1-svg-muted wt1-svg-mono">horn &lt; *krnom</text>

            <rect x="10" y="170" width="218" height="42" rx="7" class="wt1-svg-box-latent" />
            <text x="22" y="188" font-size="12" font-weight="700" class="wt1-svg-fg">Greek <tspan class="wt1-svg-primary wt1-svg-mono">*s &gt; h / #_V</tspan></text>
            <text x="22" y="204" font-size="12" class="wt1-svg-muted wt1-svg-mono">hepta &lt; *septm</text>

            <!-- Funnel Arrows -->
            <path d="M 230 35 C 272 35, 272 104, 306 106" fill="none" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-fan)" />
            <path d="M 230 87 C 266 87, 276 108, 306 111" fill="none" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-fan)" />
            <path d="M 230 139 C 266 139, 276 118, 306 116" fill="none" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-fan)" />
            <path d="M 230 191 C 272 191, 272 124, 306 121" fill="none" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-fan)" />

            <!-- Central [ h ] Hub -->
            <rect x="310" y="82" width="72" height="62" rx="12" class="wt1-svg-box-obs-focus" />
            <text x="346" y="114" text-anchor="middle" font-size="18" font-weight="700" class="wt1-svg-primary wt1-svg-mono">[ h ]</text>
            <text x="346" y="133" text-anchor="middle" font-size="12" class="wt1-svg-muted">Surface</text>

            <!-- Inverse Question -->
            <line x1="384" y1="113" x2="420" y2="113" class="wt1-svg-line-bad" stroke-dasharray="4 3" marker-end="url(#wt1-arr-fan-bad)" />
            <rect x="424" y="78" width="126" height="70" rx="10" class="wt1-svg-box-bad" />
            <text x="487" y="104" text-anchor="middle" font-size="15" font-weight="700" class="wt1-svg-bad wt1-svg-mono">f([h]) = ?</text>
            <text x="487" y="124" text-anchor="middle" font-size="12" class="wt1-svg-fg">No universal</text>
            <text x="487" y="139" text-anchor="middle" font-size="12" class="wt1-svg-fg">inverse decoder</text>
          </svg>
        </div>
        <figcaption class="wt1-figcaption">
          <strong>Figure 3.1</strong> — Sound laws are contingent historical pathways, so a model trained on Family A cannot invert Family B.
        </figcaption>
      </figure>
    </article>
    """


def _render_slot_chips(tokens: list[dict[str, str]]) -> str:
    """Render aligned word tokens as compact color-coded slot tiles."""
    parts = []
    for item in tokens:
        kind = item.get("k", "plain")
        cls = f"wt1-slot wt1-slot-{kind}"
        parts.append(f'<span class="{cls}">{_esc(item["t"])}</span>')
    return f'<div class="wt1-seg-row">{"".join(parts)}</div>'


def _render_ch4() -> str:
    # Tool Pills
    tool_pills = []
    for idx, (tid, info) in enumerate(_HARNESS_TOOLS.items()):
        pressed = "true" if idx == 0 else "false"
        tool_pills.append(
            f'<button type="button" class="wt1-pill-btn" data-wt1-tool="{_esc(tid)}" '
            f'aria-pressed="{pressed}">'
            f'<span class="font-mono text-xs opacity-75">{_esc(info["step"])}</span> '
            f'<span class="font-mono">{_esc(info["title"])}</span></button>'
        )
    init_tool = _HARNESS_TOOLS["summarize_correspondences"]
    init_in_chips = "".join(f'<span class="wt1-mini-chip font-mono">{_esc(c)}</span>' for c in init_tool["in_chips"])
    init_out_chips = "".join(f'<span class="wt1-mini-chip wt1-mini-chip-ok font-mono">{_esc(c)}</span>' for c in init_tool["out_chips"])

    # Assembly Mode Buttons & Initial Mode
    mode_btns = []
    for idx, (mid, minfo) in enumerate(_ASSEMBLY_MODES.items()):
        pressed = "true" if idx == 0 else "false"
        mode_btns.append(
            f'<button type="button" class="wt1-toggle-btn" data-wt1-asm-mode="{_esc(mid)}" '
            f'aria-pressed="{pressed}">{_esc(minfo["label"])}</button>'
        )
    init_mode = _ASSEMBLY_MODES["conditioned"]
    init_rules_html = "".join(f'<span class="wt1-mini-chip font-mono">{_esc(r)}</span>' for r in init_mode["rules"])
    init_word_rows = []
    for w, out in zip(_ASSEMBLY_WORDS, init_mode["outputs"]):
        st_cls = "wt1-proto-ok" if out["ok"] else "wt1-proto-bad"
        init_word_rows.append(
            f"<tr>"
            f'<th scope="row"><span class="wt1-gloss">{_esc(w["gloss"])}</span> <span class="wt1-cid">{_esc(w["id"])}</span></th>'
            f'<td>{_render_slot_chips(w["lang_a"])}</td>'
            f'<td>{_render_slot_chips(w["lang_b"])}</td>'
            f'<td>{_render_slot_chips(w["lang_c"])}</td>'
            f'<td><span class="wt1-proto-chip {st_cls}">{_esc(out["top1"])}</span></td>'
            f'<td class="font-mono">{_esc(out["lnp"])}</td>'
            f'<td class="text-xs wt1-muted">{_esc(out["flag"])}</td>'
            f"</tr>"
        )

    # Tree Stage Buttons & Initial Stage
    stage_btns = []
    for idx, (sid, sinfo) in enumerate(_TREE_STAGES.items()):
        pressed = "true" if idx == 0 else "false"
        stage_btns.append(
            f'<button type="button" class="wt1-toggle-btn" data-wt1-tree-stage="{_esc(sid)}" '
            f'aria-pressed="{pressed}">{_esc(sinfo["label"])}</button>'
        )
    init_stage = _TREE_STAGES["stage1"]
    init_beam_html = "".join(
        f'<div class="wt1-beam-row">'
        f'<div class="wt1-beam-top"><span class="font-mono font-bold">{_esc(b["cand"])}</span>'
        f'<span class="font-mono text-xs wt1-muted">P={_esc(b["prob"])} · ln={_esc(b["lnp"])}</span></div>'
        f'<div class="wt1-bar-track"><div class="wt1-bar-fill" style="width:{int(b["pct"])}%"></div></div>'
        f"</div>"
        for b in init_stage["beam"]
    )
    init_scope_html = "".join(
        f'<span class="wt1-mini-chip">{_esc(c)}</span>' for c in init_stage["scope_chips"]
    )

    return f"""
    <article id="wt1-ch4" data-wt-chapter="wt1-ch4" class="wt-chapter wt1-chapter space-y-5">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 04</span>
        <h2 class="wt1-ch-title">Unsupervised LLM + Deterministic Harness</h2>
      </header>

      <p class="wt1-prose-p">
        Pretraining gives an LLM a cross-linguistic typological prior over natural sound changes without needing family labels.
        A deterministic harness wraps the LLM with exact phonetic and statistical tools: the LLM proposes sound rules, and code compiles the proto-lexicon bottom-up.
      </p>

      <!-- Visual 4A: Typological Prior Scale + Interactive 5-Tool Workbench Loop -->
      <section class="wt1-subcard space-y-4" aria-labelledby="wt1-ch4a-title">
        <h3 id="wt1-ch4a-title" class="wt1-card-title">Asymmetric Typological Prior + 5-Tool Workbench Loop</h3>

        <!-- Prior Scale SVG -->
        <div class="wt1-figure wt1-figure-compact wt1-reveal">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Asymmetric diachronic prior scale">
            <svg viewBox="0 0 560 156" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch4-prior-title">
              <title id="wt1-ch4-prior-title">High prior natural lenition arrows vs crossed-out red reversal arrows</title>
              <defs>
                <marker id="wt1-arr-prior-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-ok" />
                </marker>
                <marker id="wt1-arr-prior-bad" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-bad" />
                </marker>
              </defs>

              <!-- High Prior Lane -->
              <rect x="8" y="8" width="544" height="64" rx="8" class="wt1-svg-box-ok" />
              <text x="20" y="34" font-size="12" font-weight="700" class="wt1-svg-ok">HIGH PRIOR</text>
              <text x="20" y="52" font-size="12" class="wt1-svg-muted">Natural chain</text>

              <!-- *p -> f -> h -> Ø arrow chain -->
              <rect x="130" y="22" width="32" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="146" y="43" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*p</text>
              <line x1="164" y1="38" x2="186" y2="38" class="wt1-svg-line-ok" marker-end="url(#wt1-arr-prior-ok)" />
              <rect x="190" y="22" width="28" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="204" y="43" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">f</text>
              <line x1="220" y1="38" x2="242" y2="38" class="wt1-svg-line-ok" marker-end="url(#wt1-arr-prior-ok)" />
              <rect x="246" y="22" width="28" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="260" y="43" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">h</text>
              <line x1="276" y1="38" x2="298" y2="38" class="wt1-svg-line-ok" marker-end="url(#wt1-arr-prior-ok)" />
              <rect x="302" y="22" width="28" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="316" y="43" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">Ø</text>

              <!-- *k -> tʃ / _i arrow -->
              <rect x="352" y="22" width="34" height="32" rx="6" class="wt1-svg-box-focus" />
              <text x="369" y="43" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-primary wt1-svg-mono">*k</text>
              <line x1="388" y1="38" x2="418" y2="38" class="wt1-svg-line-ok" marker-end="url(#wt1-arr-prior-ok)" />
              <rect x="422" y="22" width="118" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="481" y="43" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg wt1-svg-mono">tʃ / _&#123;i,e&#125;</text>

              <!-- Low Prior Reversal Lane -->
              <rect x="8" y="82" width="544" height="64" rx="8" class="wt1-svg-box-bad" />
              <text x="20" y="108" font-size="12" font-weight="700" class="wt1-svg-bad">LOW PRIOR</text>
              <text x="20" y="126" font-size="12" class="wt1-svg-muted">Blocked reversal</text>

              <!-- *Ø -> h -> p crossed-out arrows -->
              <rect x="130" y="96" width="32" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="146" y="117" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-muted wt1-svg-mono">*Ø</text>
              <line x1="164" y1="112" x2="210" y2="112" class="wt1-svg-line-bad" marker-end="url(#wt1-arr-prior-bad)" />
              <rect x="214" y="96" width="28" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="228" y="117" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-muted wt1-svg-mono">h</text>
              <line x1="244" y1="112" x2="290" y2="112" class="wt1-svg-line-bad" marker-end="url(#wt1-arr-prior-bad)" />
              <rect x="294" y="96" width="34" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="311" y="117" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-muted wt1-svg-mono">p</text>
              <!-- Red X overlay -->
              <line x1="176" y1="128" x2="286" y2="96" class="wt1-svg-line-bad" />
              <line x1="176" y1="96" x2="286" y2="128" class="wt1-svg-line-bad" />

              <!-- *tʃ -> k crossed out -->
              <rect x="352" y="96" width="38" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="371" y="117" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-muted wt1-svg-mono">*tʃ</text>
              <line x1="392" y1="112" x2="430" y2="112" class="wt1-svg-line-bad" marker-end="url(#wt1-arr-prior-bad)" />
              <rect x="434" y="96" width="106" height="32" rx="6" class="wt1-svg-box-muted" />
              <text x="487" y="117" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-muted wt1-svg-mono">k / _&#123;i,e&#125;</text>
              <line x1="382" y1="128" x2="458" y2="96" class="wt1-svg-line-bad" />
              <line x1="382" y1="96" x2="458" y2="128" class="wt1-svg-line-bad" />
            </svg>
          </div>
        </div>

        <!-- 5-Tool Workbench Loop SVG -->
        <div class="wt1-figure wt1-figure-compact">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="LLM and deterministic harness 5-tool loop">
            <svg viewBox="0 0 560 156" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch4b-svg-title">
              <title id="wt1-ch4b-svg-title">LLM hypothesis proposer communicating with 5 deterministic workbench tools</title>
              <defs>
                <marker id="wt1-arr-loop" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-primary" />
                </marker>
                <marker id="wt1-arr-loop-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-ok" />
                </marker>
              </defs>
              <rect x="14" y="16" width="204" height="72" rx="10" class="wt1-svg-box-obs-focus" />
              <text x="116" y="44" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-primary">LLM Hypothesis Proposer</text>
              <text x="116" y="64" text-anchor="middle" font-size="12" class="wt1-svg-fg">Applies typological prior</text>
              <text x="116" y="80" text-anchor="middle" font-size="12" class="wt1-svg-muted">Proposes P2-Slim rules</text>

              <rect x="342" y="16" width="204" height="72" rx="10" class="wt1-svg-box-ok" />
              <text x="444" y="44" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-ok">Deterministic Workbench</text>
              <text x="444" y="64" text-anchor="middle" font-size="12" class="wt1-svg-fg">Fisher p · Align · Outgroups</text>
              <text x="444" y="80" text-anchor="middle" font-size="12" class="wt1-svg-muted">Dry-run + 5% guard + beam</text>

              <path d="M 222 38 Q 282 16 338 38" fill="none" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-loop)" />
              <text x="280" y="18" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-primary">Rule Claim</text>

              <path d="M 338 68 Q 282 90 222 68" fill="none" class="wt1-svg-line-ok" marker-end="url(#wt1-arr-loop-ok)" />
              <text x="280" y="102" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-ok" id="wt1-svg-active-tool">01 · summarize_correspondences</text>

              <!-- 5-Step Tool Rail (clickable — synced with tool pills below) -->
              <rect x="14" y="116" width="96" height="28" rx="6" class="wt1-svg-box-focus wt1-svg-clickable" data-wt1-rail="summarize_correspondences" role="button" tabindex="0" aria-label="Inspect tool 01 Screen: summarize_correspondences" />
              <text x="62" y="135" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-primary wt1-svg-clickable" data-wt1-rail-txt="summarize_correspondences">01 Screen</text>

              <rect x="122" y="116" width="96" height="28" rx="6" class="wt1-svg-box-muted wt1-svg-clickable" data-wt1-rail="get_alignments" role="button" tabindex="0" aria-label="Inspect tool 02 Align: get_alignments" />
              <text x="170" y="135" text-anchor="middle" font-size="12" font-weight="600" class="wt1-svg-muted wt1-svg-clickable" data-wt1-rail-txt="get_alignments">02 Align</text>

              <rect x="230" y="116" width="96" height="28" rx="6" class="wt1-svg-box-muted wt1-svg-clickable" data-wt1-rail="polarize" role="button" tabindex="0" aria-label="Inspect tool 03 Polarize: polarize" />
              <text x="278" y="135" text-anchor="middle" font-size="12" font-weight="600" class="wt1-svg-muted wt1-svg-clickable" data-wt1-rail-txt="polarize">03 Polarize</text>

              <rect x="338" y="116" width="96" height="28" rx="6" class="wt1-svg-box-muted wt1-svg-clickable" data-wt1-rail="test_proto_assembly" role="button" tabindex="0" aria-label="Inspect tool 04 Dry-Run: test_proto_assembly" />
              <text x="386" y="135" text-anchor="middle" font-size="12" font-weight="600" class="wt1-svg-muted wt1-svg-clickable" data-wt1-rail-txt="test_proto_assembly">04 Dry-Run</text>

              <rect x="446" y="116" width="100" height="28" rx="6" class="wt1-svg-box-muted wt1-svg-clickable" data-wt1-rail="commit_reconstruction" role="button" tabindex="0" aria-label="Inspect tool 05 Commit: commit_reconstruction" />
              <text x="496" y="135" text-anchor="middle" font-size="12" font-weight="600" class="wt1-svg-muted wt1-svg-clickable" data-wt1-rail-txt="commit_reconstruction">05 Commit</text>
            </svg>
          </div>
        </div>

        <div class="wt1-pill-strip" role="group" aria-label="Harness tools">
          {"".join(tool_pills)}
        </div>

        <div id="wt1-ch4b-inspector" class="wt1-tool-panel space-y-2.5" aria-live="polite">
          <div class="wt1-callout-head">
            <span class="wt1-badge wt1-badge-primary font-mono" id="wt1-tool-name">{_esc(init_tool["title"])}</span>
            <strong class="text-sm" id="wt1-tool-role">{_esc(init_tool["role"])}</strong>
          </div>
          <div class="wt1-io-grid">
            <div class="wt1-io-box">
              <div class="wt1-micro-label" id="wt1-tool-in-lbl">Input: {_esc(init_tool["in_label"])}</div>
              <div class="wt1-chip-wrap" id="wt1-tool-in-chips">{init_in_chips}</div>
            </div>
            <div class="wt1-io-op">
              <span class="wt1-badge wt1-badge-primary" id="wt1-tool-op">{_esc(init_tool["op_label"])}</span>
            </div>
            <div class="wt1-io-box wt1-io-box-ok">
              <div class="wt1-micro-label" id="wt1-tool-out-lbl">Output: {_esc(init_tool["out_label"])}</div>
              <div class="wt1-chip-wrap" id="wt1-tool-out-chips">{init_out_chips}</div>
            </div>
          </div>
          <div class="text-xs wt1-muted" id="wt1-tool-caption">{_esc(init_tool["caption"])}</div>
        </div>
      </section>

      <!-- Visual 4B: Interactive Sandbox — Predict Rules, Not Words -->
      <section class="wt1-subcard space-y-3" aria-labelledby="wt1-ch4c-title">
        <h3 id="wt1-ch4c-title" class="wt1-card-title">Predict Rules, Not Words (R04 / R06 Blind Set)</h3>

        <div class="wt1-btn-grid" role="group" aria-label="Rule assembly hypothesis selector">
          {"".join(mode_btns)}
        </div>

        <div id="wt1-ch4c-status" class="wt1-callout space-y-2.5" aria-live="polite">
          <div class="wt1-callout-head">
            <span class="wt1-badge wt1-badge-success" id="wt1-asm-badge">{_esc(init_mode["badge"])}</span>
          </div>

          <!-- Visual Gauges -->
          <div class="wt1-gauge-grid-3">
            <div class="wt1-gauge-card">
              <div class="wt1-gauge-top">
                <span class="wt1-telemetry-k">Regularity</span>
                <span class="wt1-telemetry-v font-mono" id="wt1-asm-reg-txt">{_esc(init_mode["reg_text"])}</span>
              </div>
              <div class="wt1-bar-track"><div id="wt1-asm-reg-bar" class="wt1-bar-fill wt1-bar-ok" style="width:{init_mode["reg_pct"]}%"></div></div>
            </div>
            <div class="wt1-gauge-card">
              <div class="wt1-gauge-top">
                <span class="wt1-telemetry-k">Unaccounted (≤5% limit)</span>
                <span class="wt1-telemetry-v font-mono" id="wt1-asm-unacc-txt">{_esc(init_mode["unacc_text"])}</span>
              </div>
              <div class="wt1-bar-track"><div id="wt1-asm-unacc-bar" class="wt1-bar-fill wt1-bar-ok" style="width:{init_mode["unacc_pct"]}%"></div></div>
            </div>
            <div class="wt1-gauge-card">
              <div class="wt1-gauge-top">
                <span class="wt1-telemetry-k">Vowel / Affix Flag</span>
              </div>
              <div class="font-mono text-xs font-bold wt1-fg" id="wt1-asm-guard">{_esc(init_mode["vowel_flag"])}</div>
            </div>
          </div>

          <div class="wt1-chip-wrap" id="wt1-asm-rules">{init_rules_html}</div>
          <div class="text-xs wt1-muted" id="wt1-asm-summary">{_esc(init_mode["summary"])}</div>
        </div>

        <div class="wt1-table-wrap" tabindex="0" role="region" aria-label="Deterministic rule-assembled proto-forms">
          <table class="wt1-table wt1-table-compact" id="wt1-ch4c-table">
            <thead>
              <tr>
                <th scope="col">Concept</th>
                <th scope="col">Lang A</th>
                <th scope="col">Lang B</th>
                <th scope="col">Lang C</th>
                <th scope="col">Assembled Rank-1</th>
                <th scope="col">ln(p)</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody id="wt1-asm-tbody">{"".join(init_word_rows)}</tbody>
          </table>
        </div>
      </section>

      <!-- Visual 4C: Interactive 3-Stage Bottom-Up Tree Climber -->
      <section class="wt1-subcard space-y-3" aria-labelledby="wt1-ch4d-title">
        <h3 id="wt1-ch4d-title" class="wt1-card-title">Climbing the Tree in Isolated Bottom-Up Sessions</h3>

        <div class="wt1-btn-grid-3" role="group" aria-label="Tree traversal stage stepper">
          {"".join(stage_btns)}
        </div>

        <div class="wt1-grid-asym">
          <div class="wt1-figure wt1-figure-compact">
            <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Bottom-up Polynesian traversal diagram">
              <svg id="wt1-ch4d-tree-svg" viewBox="0 0 540 256" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch4d-svg-title">
                <title id="wt1-ch4d-svg-title">Polynesian bottom-up traversal across marquesic, central_eastern, and proto_polynesian</title>
                <path d="M 64 132 H 126 V 50 H 382" class="wt1-svg-branch" />
                <path d="M 126 50 V 30 H 382" class="wt1-svg-branch" />
                <path d="M 126 50 V 70 H 382" class="wt1-svg-branch" />

                <path d="M 64 132 V 190 H 154" class="wt1-svg-branch" />
                <path d="M 154 190 V 102 H 382" class="wt1-svg-branch" />
                <path d="M 154 190 V 186 H 236" class="wt1-svg-branch" />

                <path d="M 236 186 V 144 H 312" class="wt1-svg-branch" />
                <path d="M 312 144 V 130 H 382" class="wt1-svg-branch" />
                <path d="M 312 144 V 160 H 382" class="wt1-svg-branch" />

                <path d="M 236 186 V 222 H 312" class="wt1-svg-branch" />
                <path d="M 312 222 V 204 H 382" class="wt1-svg-branch" />
                <path d="M 312 222 V 240 H 382" class="wt1-svg-branch" />

                <circle cx="382" cy="30" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Tongan" />
                <text x="392" y="34" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Tongan">Tongan</text>

                <circle cx="382" cy="70" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Niuean" />
                <text x="392" y="74" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Niuean">Niuean</text>

                <circle cx="382" cy="102" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Samoan" />
                <text x="392" y="106" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Samoan">Samoan</text>

                <circle cx="382" cy="130" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Hawaiian" />
                <text x="392" y="134" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Hawaiian">Hawaiian</text>

                <circle cx="382" cy="160" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="NorthMarquesan" />
                <text x="392" y="164" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="NorthMarquesan">N. Marquesan</text>

                <circle cx="382" cy="204" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Maori" />
                <text x="392" y="208" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Maori">Maori</text>

                <circle cx="382" cy="240" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Tahitian" />
                <text x="392" y="244" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Tahitian">Tahitian</text>

                <circle cx="126" cy="50" r="6.5" class="wt1-svg-dot-latent" data-wt1-tree-dot="tongic" />
                <text x="120" y="40" text-anchor="end" font-size="12" class="wt1-svg-muted" data-wt1-tree-node="tongic">tongic</text>

                <circle cx="154" cy="190" r="6.5" class="wt1-svg-dot-latent" data-wt1-tree-dot="nuclear_polynesian" />
                <text x="148" y="208" text-anchor="end" font-size="12" class="wt1-svg-muted" data-wt1-tree-node="nuclear_polynesian">nuclear_pn</text>

                <circle cx="236" cy="186" r="7" class="wt1-svg-dot-latent" data-wt1-tree-dot="central_eastern" />
                <text x="230" y="174" text-anchor="end" font-size="12" class="wt1-svg-muted" data-wt1-tree-node="central_eastern">central_east</text>

                <circle cx="312" cy="144" r="7.5" class="wt1-svg-dot-active" data-wt1-tree-dot="marquesic" />
                <text x="304" y="134" text-anchor="end" font-size="12" font-weight="700" class="wt1-svg-primary" data-wt1-tree-node="marquesic">marquesic</text>

                <circle cx="312" cy="222" r="7.5" class="wt1-svg-dot-active" data-wt1-tree-dot="tahitic" />
                <text x="304" y="238" text-anchor="end" font-size="12" font-weight="700" class="wt1-svg-primary" data-wt1-tree-node="tahitic">tahitic</text>

                <circle cx="64" cy="132" r="8" class="wt1-svg-dot-latent" data-wt1-tree-dot="proto_polynesian" />
                <text x="64" y="114" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-muted" data-wt1-tree-node="proto_polynesian">proto_pn</text>
              </svg>
            </div>
            <figcaption class="wt1-figcaption">
              <strong>Figure 4.1</strong> — Blue = active node; green = feeding children (--survey-child-beam-top-k 3); ink = outgroups.
            </figcaption>
          </div>

          <div class="wt1-callout space-y-2.5" id="wt1-ch4d-panel" aria-live="polite">
            <h4 class="wt1-card-title text-sm" id="wt1-tree-headline">{_esc(init_stage["headline"])}</h4>
            <div class="wt1-mini-panel space-y-2">
              <div class="wt1-micro-label">Emitted Candidate Beam (1408 HEAR)</div>
              <div id="wt1-tree-beam" class="space-y-1.5">{init_beam_html}</div>
            </div>
            <div class="wt1-chip-wrap" id="wt1-tree-iso">{init_scope_html}</div>
            <div class="text-xs wt1-muted" id="wt1-tree-detail">{_esc(init_stage["detail"])}</div>
          </div>
        </div>
      </section>
    </article>
    """


def _render_ch5() -> str:
    exhibit_pills = []
    for idx, (eid, einfo) in enumerate(_B10B_EXHIBITS.items()):
        pressed = "true" if idx == 0 else "false"
        exhibit_pills.append(
            f'<button type="button" class="wt1-pill-btn" data-wt1-exhibit="{_esc(eid)}" '
            f'aria-pressed="{pressed}">{_esc(einfo["pill"])}</button>'
        )
    init_ex = _B10B_EXHIBITS["ppn_longo"]

    conf_btns = []
    for idx, (cid, cinfo) in enumerate(_CONFIDENCE_COMPARISON.items()):
        pressed = "true" if idx == 0 else "false"
        conf_btns.append(
            f'<button type="button" class="wt1-toggle-btn" data-wt1-conf="{_esc(cid)}" '
            f'aria-pressed="{pressed}">{_esc(cinfo["label"])}</button>'
        )
    init_conf = _CONFIDENCE_COMPARISON["b10b_vs_r04"]

    return f"""
    <article id="wt1-ch5" data-wt-chapter="wt1-ch5" class="wt-chapter wt1-chapter space-y-5">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 05</span>
        <h2 class="wt1-ch-title">The Pretraining Contamination Trap</h2>
      </header>

      <p class="wt1-prose-p">
        That pretraining knowledge carries a fatal evaluation flaw: the LLM has already read published reconstructions.
        In live <span class="font-mono">B10b</span> runs, it leaked memorized proto-forms and collapsed its confidence—motivating brand-new synthetic language families.
      </p>

      <!-- Visual 5A: Leakage Bar Chart SVG + Interactive 2-Box Memory-Leak Cards -->
      <div class="wt1-card space-y-3">
        <h3 class="wt1-card-title">B10b Memorization Leakage (gemini-3.8-flash)</h3>

        <div class="wt1-figure wt1-figure-compact wt1-reveal">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="B10b rationale leakage rates bar chart">
            <svg viewBox="0 0 560 124" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch5a-svg-title">
              <title id="wt1-ch5a-svg-title">Share of committed shared claims citing memorized facts in B10b</title>
              <line x1="150" y1="18" x2="150" y2="90" class="wt1-svg-axis" />
              <line x1="150" y1="90" x2="520" y2="90" class="wt1-svg-axis" />
              <text x="150" y="108" text-anchor="middle" font-size="12" class="wt1-svg-muted">0%</text>
              <line x1="270" y1="18" x2="270" y2="90" class="wt1-svg-grid" />
              <text x="270" y="108" text-anchor="middle" font-size="12" class="wt1-svg-muted">20%</text>
              <line x1="390" y1="18" x2="390" y2="90" class="wt1-svg-grid" />
              <text x="390" y="108" text-anchor="middle" font-size="12" class="wt1-svg-muted">40%</text>

              <text x="142" y="42" text-anchor="end" font-size="13" font-weight="600" class="wt1-svg-fg">Burmish (B10b)</text>
              <rect x="150" y="25" width="207.6" height="24" rx="4" class="wt1-svg-bar-warn" />
              <text x="366" y="42" font-size="12" font-weight="700" class="wt1-svg-fg">34.6% (47 / 136)</text>

              <text x="142" y="76" text-anchor="end" font-size="13" font-weight="600" class="wt1-svg-fg">Polynesian (B10b)</text>
              <rect x="150" y="59" width="86.4" height="24" rx="4" class="wt1-svg-bar-primary" />
              <text x="244" y="76" font-size="12" font-weight="700" class="wt1-svg-fg">14.4% (27 / 187)</text>
            </svg>
          </div>
          <figcaption class="wt1-figcaption">
            <strong>Figure 5.1</strong> — Share of <span class="font-mono">approved_shared_claims</span> reciting external proto-forms, ethnonyms, or borrowing notes absent from input.
          </figcaption>
        </div>

        <div class="wt1-pill-strip" role="group" aria-label="B10b verbatim leakage exhibits">
          {"".join(exhibit_pills)}
        </div>

        <div id="wt1-ch5-exhibit" class="wt1-callout space-y-2.5" aria-live="polite">
          <div class="wt1-callout-head">
            <span class="wt1-badge wt1-badge-error" id="wt1-ex-tag">{_esc(init_ex["defect_tag"])}</span>
            <span class="font-mono text-xs wt1-muted" id="wt1-ex-scope">{_esc(init_ex["scope"])}</span>
          </div>
          <div class="wt1-diff-grid">
            <div class="wt1-diff-box wt1-diff-in">
              <div class="wt1-micro-label">Input Payload Provided</div>
              <div class="font-mono text-xs wt1-fg" id="wt1-ex-in">{_esc(init_ex["input_box"])}</div>
            </div>
            <div class="wt1-diff-box wt1-diff-leak">
              <div class="wt1-micro-label">Leaked From Pretraining</div>
              <div class="font-mono text-xs wt1-fg" id="wt1-ex-leak">{_esc(init_ex["leaked_box"])}</div>
            </div>
          </div>
          <div class="text-xs wt1-muted" id="wt1-ex-exp">{_esc(init_ex["caption"])}</div>
        </div>
      </div>

      <!-- Visual 5B: Confidence Collapse Histogram SVG + 3 Visual Blind-Spot Icons -->
      <div class="wt1-card space-y-4">
        <div class="wt1-card-head">
          <h3 class="wt1-card-title">Confidence Calibration Collapse + 3 Benchmark Blind Spots</h3>
          <div class="wt1-seg-toggle" role="group" aria-label="Confidence comparison dataset">
            {"".join(conf_btns)}
          </div>
        </div>

        <div class="wt1-figure wt1-figure-compact">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Commitment confidence distribution chart">
            <svg id="wt1-ch5b-svg" viewBox="0 0 560 250" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch5b-svg-title">
              <title id="wt1-ch5b-svg-title">Confidence bin shares comparing B10b real families against blind synthetic benchmarks</title>
            </svg>
          </div>
          <figcaption class="wt1-figcaption">
            <strong>Figure 5.2</strong> — <span id="wt1-ch5b-cap-text">{_esc(init_conf["caption"])}</span>
            <span class="font-mono text-xs wt1-muted ml-1" id="wt1-ch5b-footnote">{_esc(init_conf["footnote"])}</span>
          </figcaption>
        </div>

        <!-- 3 Visual Blind-Spot Icon Cards (SVGs, not prose cards!) -->
        <div class="wt1-grid-3">
          <div class="wt1-icon-card">
            <svg width="46" height="46" viewBox="0 0 48 48" class="shrink-0" role="img" aria-label="Missing internal tree nodes">
              <path d="M 10 24 H 22 M 22 24 L 34 12 M 22 24 L 34 36" class="wt1-svg-line-muted" fill="none" />
              <circle cx="10" cy="24" r="6" class="wt1-svg-box-bad" />
              <text x="10" y="28" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-bad">?</text>
              <circle cx="22" cy="24" r="5" class="wt1-svg-box-bad" />
              <circle cx="36" cy="12" r="4" class="wt1-svg-dot-obs" />
              <circle cx="36" cy="36" r="4" class="wt1-svg-dot-obs" />
            </svg>
            <div>
              <div class="text-sm font-bold wt1-fg">0 Intermediate Gold Nodes</div>
              <div class="text-xs wt1-muted">Polynesian 0/6 · Burmish proxy N=37</div>
            </div>
          </div>

          <div class="wt1-icon-card">
            <svg width="46" height="46" viewBox="0 0 48 48" class="shrink-0" role="img" aria-label="Loans pre-filtered out">
              <polygon points="8,10 40,10 28,26 28,38 20,38 20,26" class="wt1-svg-box-warn" />
              <line x1="34" y1="30" x2="44" y2="40" class="wt1-svg-line-bad" />
              <line x1="44" y1="30" x2="34" y2="40" class="wt1-svg-line-bad" />
              <text x="24" y="21" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-warn">0</text>
            </svg>
            <div>
              <div class="text-sm font-bold wt1-fg">Loans Pre-Filtered</div>
              <div class="text-xs wt1-muted">Strips 38,509 Lexibank loans &amp; turnover</div>
            </div>
          </div>

          <div class="wt1-icon-card">
            <svg width="46" height="46" viewBox="0 0 48 48" class="shrink-0" role="img" aria-label="Textbook memorization leak">
              <rect x="8" y="10" width="24" height="28" rx="4" class="wt1-svg-box-focus" />
              <text x="20" y="29" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-primary wt1-svg-mono">*</text>
              <path d="M 32 24 H 42" class="wt1-svg-line-bad" />
              <circle cx="42" cy="24" r="3.5" class="wt1-svg-dot-active" />
            </svg>
            <div>
              <div class="text-sm font-bold wt1-fg">Memorized Answers</div>
              <div class="text-xs wt1-muted">14–35% leaks · 0/54 Burmish tone exact</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Compact Numeric Scorecard (Zero Prose) -->
      <details class="wt1-details">
        <summary class="wt1-details-summary">Full B10b Scorecard Table (gemini-3.8-flash · 10 Nodes · 1,640 Commitments)</summary>
        <div class="wt1-details-body">
          <div class="wt1-table-wrap" tabindex="0" role="region" aria-label="B10b benchmark scorecard">
            <table class="wt1-table wt1-table-compact">
              <thead>
                <tr>
                  <th scope="col">Benchmark Node</th>
                  <th scope="col">Top-1 Exact</th>
                  <th scope="col">Beam-5</th>
                  <th scope="col">Mean NED</th>
                  <th scope="col">No-Tone Top-1</th>
                  <th scope="col">Root Unacc.</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row" class="font-mono">proto_burmish (54)</th>
                  <td class="font-mono">0/54 (0.0%)</td>
                  <td class="font-mono">2/54 (3.7%)</td>
                  <td class="font-mono">0.6362</td>
                  <td class="font-mono">11/54 (20.4%)</td>
                  <td class="font-mono">36.1%</td>
                </tr>
                <tr>
                  <th scope="row" class="font-mono">burmic proxy (37)</th>
                  <td class="font-mono">1/37 (2.7%)</td>
                  <td class="font-mono">1/37 (2.7%)</td>
                  <td class="font-mono">0.7033</td>
                  <td class="font-mono">1/37 (2.7%)</td>
                  <td class="font-mono">—</td>
                </tr>
                <tr>
                  <th scope="row" class="font-mono">proto_polynesian (46)</th>
                  <td class="font-mono">30/46 (65.2%)</td>
                  <td class="font-mono">34/46 (73.9%)</td>
                  <td class="font-mono">0.1535</td>
                  <td class="font-mono">30/46 (0.140 NED)</td>
                  <td class="font-mono">16.6%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </details>

      <!-- Bottom Visual Bridge Button -->
      <div class="wt1-cta-card">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <span class="wt1-sub-kicker">Next · Part II</span>
          <span class="text-xs wt1-muted">Fresh ground-truth trees · Zero memorization</span>
        </div>
        <button type="button" data-wt-nav="part-2" class="wt1-cta-btn">
          Part II: Evolving De-Contaminated Language Families &#8594;
        </button>
      </div>
    </article>
    """


def render_part1_html() -> str:
    """Return full HTML markup for Part I (5 visual-first interactive chapters)."""
    chapters_html = "\n".join(
        [
            _render_ch1(),
            _render_ch2(),
            _render_ch3(),
            _render_ch4(),
            _render_ch5(),
        ]
    )
    return (
        '<div id="wt1-root" class="wt1-root space-y-10 sm:space-y-12">\n'
        f"{chapters_html}\n"
        "</div>"
    )


def render_part1_css() -> str:
    """Return pure CSS (without <style> tags) strictly scoped to #wt1-root / .wt1-*."""
    return r"""
#wt1-root {
  color: var(--foreground);
  overflow-wrap: break-word;
  font-size: 15px;
  line-height: 1.55;
  min-width: 0;
  max-width: 100%;
}
#wt1-root .text-xs {
  font-size: max(12px, 0.75rem);
  line-height: 1.4;
}
#wt1-root h2,
#wt1-root h3,
#wt1-root h4 {
  text-wrap: balance;
  color: var(--foreground);
}
#wt1-root p {
  text-wrap: pretty;
  min-width: 0;
}
#wt1-root code,
#wt1-root .font-mono {
  overflow-wrap: anywhere;
}

.wt1-chapter {
  min-width: 0;
  max-width: 100%;
}
.wt1-ch-header {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  padding-bottom: 0.45rem;
  border-bottom: 1px solid var(--border);
}
.wt1-ch-num {
  font-size: max(12px, 0.75rem);
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--primary);
}
.wt1-ch-title {
  margin: 0;
  font-size: clamp(1.2rem, 2.5vw, 1.55rem);
  font-weight: 700;
  line-height: 1.25;
}
.wt1-prose-p {
  margin: 0;
  font-size: 0.94rem;
  color: var(--foreground);
  max-width: 68ch;
}
.wt1-muted {
  color: var(--muted-foreground);
}
.wt1-fg {
  color: var(--foreground);
}

.wt1-card,
.wt1-subcard {
  border-radius: 0.875rem;
  border: 1px solid var(--border);
  background: var(--card);
  padding: 0.9rem;
  min-width: 0;
}
@media (min-width: 640px) {
  .wt1-card,
  .wt1-subcard {
    padding: 1.15rem;
  }
}
.wt1-card-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.65rem;
}
.wt1-fig-head {
  margin-bottom: 0.5rem;
}
.wt1-card-title {
  margin: 0;
  font-size: 1rem;
  font-weight: 700;
  line-height: 1.3;
}
.wt1-card-sub {
  margin: 0.2rem 0 0;
  font-size: 0.84rem;
  color: var(--muted-foreground);
}
.wt1-sub-kicker {
  font-size: max(12px, 0.75rem);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--primary);
}
.wt1-micro-label {
  font-size: max(12px, 0.76rem);
  font-weight: 700;
  color: var(--muted-foreground);
}

.wt1-grid-3,
.wt1-grid-4,
.wt1-grid-asym {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.75rem;
}
.wt1-grid-3 > *,
.wt1-grid-4 > *,
.wt1-grid-asym > * {
  min-width: 0;
}
@media (min-width: 440px) {
  .wt1-grid-4 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
@media (min-width: 768px) {
  .wt1-grid-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
@media (min-width: 1024px) {
  .wt1-grid-4 {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }
  .wt1-grid-asym {
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
    align-items: start;
  }
}

.wt1-mini-fig {
  margin: 0;
  border-radius: 0.65rem;
  border: 1px solid var(--card-border);
  background: var(--content);
  padding: 0.45rem;
  min-width: 0;
}
.wt1-mini-panel {
  border-radius: 0.625rem;
  border: 1px solid var(--card-border);
  background: var(--content);
  padding: 0.65rem 0.75rem;
  min-width: 0;
}
.wt1-icon-card {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.7rem;
  border-radius: 0.65rem;
  border: 1px solid var(--card-border);
  background: var(--content);
  min-width: 0;
}

/* Buttons, Toggles & Pills */
#wt1-root button,
#wt1-root summary {
  touch-action: manipulation;
  cursor: pointer;
}
#wt1-root button:focus-visible,
#wt1-root summary:focus-visible,
#wt1-root [tabindex="0"]:focus-visible {
  outline: 2px solid var(--primary);
  outline-offset: 2px;
}

.wt1-seg-toggle {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  padding: 0.25rem;
  border-radius: 0.625rem;
  border: 1px solid var(--border);
  background: var(--content);
}
.wt1-btn-grid,
.wt1-btn-grid-3 {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.4rem;
}
@media (min-width: 640px) {
  .wt1-btn-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .wt1-btn-grid-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
@media (min-width: 1280px) {
  .wt1-btn-grid {
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }
}

.wt1-toggle-btn {
  border-radius: 0.45rem;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--foreground);
  font-size: max(12px, 0.8rem);
  font-weight: 600;
  padding: 0.42rem 0.72rem;
  text-align: left;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease, transform 0.12s ease;
}
.wt1-toggle-btn:hover {
  background: var(--accent);
  border-color: var(--primary);
}
.wt1-toggle-btn[aria-pressed="true"] {
  background: var(--primary);
  border-color: var(--primary);
  color: var(--primary-foreground);
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.16);
}

.wt1-pill-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}
.wt1-pill-btn {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  max-inline-size: 100%;
  gap: 0.28rem;
  padding: 0.32rem 0.65rem;
  border-radius: 9999px;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--foreground);
  font-size: max(12px, 0.78rem);
  font-weight: 600;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease, transform 0.12s ease;
}
.wt1-pill-btn:hover {
  background: var(--accent);
  border-color: var(--primary);
  color: var(--primary);
}
.wt1-pill-btn[aria-pressed="true"] {
  border-color: var(--primary);
  background: color-mix(in srgb, var(--primary) 16%, var(--card));
  color: var(--primary);
  box-shadow: inset 0 0 0 1px var(--primary);
}
.wt1-svg-clickable {
  cursor: pointer;
}
.wt1-svg-clickable:hover {
  stroke: var(--primary);
}
@media (prefers-reduced-motion: no-preference) {
  .wt1-toggle-btn:hover,
  .wt1-pill-btn:hover,
  .wt1-seg-btn:hover {
    transform: translateY(-1px);
  }
}
.wt1-pill-arrow {
  color: var(--muted-foreground);
}

@media (pointer: coarse) {
  #wt1-root button:not(.wt1-seg-btn),
  #wt1-root summary {
    min-block-size: 44px;
    min-inline-size: 44px;
  }
  #wt1-root .wt1-seg-btn {
    min-block-size: 32px;
    min-inline-size: 26px;
    padding-inline: 0.35rem;
  }
}

/* Badges & Visual Status Chips */
.wt1-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.15rem 0.55rem;
  border-radius: 9999px;
  border: 1px solid var(--border);
  font-size: max(12px, 0.75rem);
  font-weight: 700;
  line-height: 1.3;
  max-inline-size: 100%;
  flex-wrap: wrap;
}
.wt1-badge-primary {
  border-color: var(--primary);
  color: var(--primary);
  background: color-mix(in srgb, var(--primary) 12%, transparent);
}
.wt1-badge-success {
  border-color: var(--success);
  color: var(--success);
  background: color-mix(in srgb, var(--success) 12%, transparent);
}
.wt1-badge-warning {
  border-color: var(--warning);
  color: var(--warning);
  background: color-mix(in srgb, var(--warning) 12%, transparent);
}
.wt1-badge-error {
  border-color: var(--error);
  color: var(--error);
  background: color-mix(in srgb, var(--error) 12%, transparent);
}

.wt1-chip-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}
.wt1-mini-chip {
  display: inline-flex;
  align-items: center;
  padding: 0.18rem 0.48rem;
  border-radius: 0.4rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  color: var(--foreground);
  font-size: max(12px, 0.75rem);
  font-weight: 600;
}
.wt1-mini-chip-ok {
  border-color: color-mix(in srgb, var(--success) 45%, var(--border));
  background: color-mix(in srgb, var(--success) 10%, var(--card));
}

.wt1-chip-pair,
.wt1-diff-grid,
.wt1-gauge-grid,
.wt1-gauge-grid-3 {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.55rem;
}
@media (min-width: 640px) {
  .wt1-chip-pair,
  .wt1-diff-grid,
  .wt1-gauge-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .wt1-gauge-grid-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
.wt1-status-chip {
  display: flex;
  flex-direction: column;
  gap: 0.12rem;
  padding: 0.45rem 0.6rem;
  border-radius: 0.5rem;
  border: 1px solid var(--card-border);
  background: var(--card);
}
.wt1-chip-bad {
  border-left: 3px solid var(--error);
}
.wt1-chip-ok {
  border-left: 3px solid var(--success);
}
.wt1-chip-k {
  font-size: max(12px, 0.75rem);
  font-weight: 700;
  color: var(--muted-foreground);
}
.wt1-chip-v {
  font-size: max(12px, 0.8rem);
  font-weight: 600;
  color: var(--foreground);
}

.wt1-io-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.5rem;
  align-items: center;
}
@media (min-width: 768px) {
  .wt1-io-grid {
    grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
  }
}
.wt1-io-box {
  padding: 0.55rem 0.65rem;
  border-radius: 0.5rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  min-width: 0;
}
.wt1-io-box-ok {
  border-color: color-mix(in srgb, var(--success) 45%, var(--border));
}
.wt1-io-op {
  display: flex;
  justify-content: center;
}

.wt1-diff-box {
  padding: 0.55rem 0.65rem;
  border-radius: 0.5rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}
.wt1-diff-in {
  border-left: 3px solid var(--primary);
}
.wt1-diff-leak {
  border-left: 3px solid var(--error);
  background: color-mix(in srgb, var(--error) 8%, var(--card));
}

.wt1-gauge-card {
  padding: 0.5rem 0.65rem;
  border-radius: 0.5rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}
.wt1-gauge-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.4rem;
  font-size: max(12px, 0.78rem);
}
.wt1-bar-track {
  height: 7px;
  border-radius: 9999px;
  background: var(--border);
  overflow: hidden;
}
.wt1-bar-fill {
  height: 100%;
  border-radius: 9999px;
  background: var(--primary);
  transition: width 0.2s ease;
}
.wt1-bar-ok {
  background: var(--success);
}
.wt1-bar-warn {
  background: var(--warning);
}
.wt1-bar-bad {
  background: var(--error);
}

/* Callouts & Wink */
.wt1-callout,
.wt1-tool-panel {
  border-radius: 0.75rem;
  border: 1px solid var(--card-border);
  border-left: 4px solid var(--primary);
  background: var(--content);
  padding: 0.75rem 0.9rem;
  min-width: 0;
}
.wt1-callout-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}
.wt1-wink {
  font-size: max(12px, 0.8rem);
  color: var(--primary);
  font-weight: 600;
  border-top: 1px dashed var(--border);
  padding-top: 0.5rem;
}

/* Tables & Segment Chips */
.wt1-table-wrap {
  overflow-x: auto;
  overscroll-behavior-x: contain;
  max-inline-size: 100%;
  border-radius: 0.625rem;
  border: 1px solid var(--card-border);
  background: var(--content);
  -webkit-overflow-scrolling: touch;
}
.wt1-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  text-align: left;
  font-size: max(12px, 0.82rem);
}
.wt1-table thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  background: var(--sidebar);
  color: var(--muted-foreground);
  font-size: max(12px, 0.75rem);
  font-weight: 700;
  padding: 0.5rem 0.6rem;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
.wt1-table tbody th,
.wt1-table tbody td {
  padding: 0.48rem 0.6rem;
  border-bottom: 1px solid var(--card-border);
  vertical-align: top;
}
.wt1-table tbody tr:last-child th,
.wt1-table tbody tr:last-child td {
  border-bottom: none;
}
.wt1-th-sticky {
  position: sticky;
  left: 0;
  z-index: 1;
  background: var(--content);
  border-right: 1px solid var(--card-border);
}
.wt1-table thead th.wt1-th-sticky {
  z-index: 3;
  background: var(--sidebar);
}
.wt1-gloss {
  display: block;
  font-weight: 700;
  color: var(--foreground);
  white-space: nowrap;
}
.wt1-cid {
  display: block;
  font-size: max(12px, 0.75rem);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-weight: 500;
  color: var(--muted-foreground);
}

.wt1-seg-row {
  display: inline-flex;
  align-items: center;
  gap: 0.2rem;
  white-space: nowrap;
}
.wt1-seg-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 1.6rem;
  padding: 0.16rem 0.38rem;
  border-radius: 0.375rem;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--foreground);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: max(12px, 0.82rem);
  font-weight: 700;
  box-shadow: 0 1.5px 0 var(--border);
  transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease, transform 0.12s ease;
}
.wt1-seg-btn:hover {
  border-color: var(--primary);
  background: var(--accent);
  color: var(--primary);
}
.wt1-seg-btn[aria-pressed="true"],
.wt1-seg-btn.wt1-seg-active {
  border-color: var(--primary);
  background: var(--primary);
  color: var(--primary-foreground);
}
.wt1-seg-prefix {
  border-style: dashed;
  border-color: var(--warning);
  color: var(--warning);
}
.wt1-seg-prefix[aria-pressed="true"],
.wt1-seg-prefix.wt1-seg-active {
  border-style: solid;
  border-color: var(--warning);
  background: color-mix(in srgb, var(--warning) 20%, transparent);
  color: var(--foreground);
}
.wt1-seg-vowel {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: max(12px, 0.82rem);
  color: var(--muted-foreground);
  padding: 0 0.1rem;
}
.wt1-slot {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 1.35rem;
  padding: 0.08rem 0.28rem;
  border-radius: 0.3rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: max(12px, 0.8rem);
  font-weight: 600;
  border: 1px solid transparent;
}
.wt1-slot-plain,
.wt1-slot-ctx_back {
  color: var(--muted-foreground);
}
.wt1-slot-slot {
  border-color: var(--border);
  background: var(--card);
  color: var(--foreground);
  font-weight: 700;
}
.wt1-slot-slot_shift {
  border-color: var(--primary);
  background: color-mix(in srgb, var(--primary) 15%, var(--card));
  color: var(--primary);
  font-weight: 700;
}
.wt1-slot-ctx_front {
  border-color: color-mix(in srgb, var(--success) 50%, var(--border));
  background: color-mix(in srgb, var(--success) 10%, var(--card));
  color: var(--success);
}
.wt1-slot-prefix {
  border-style: dashed;
  border-color: var(--warning);
  color: var(--warning);
}

.wt1-proto-cell {
  min-width: 10.5rem;
}
.wt1-proto-chip {
  display: inline-block;
  padding: 0.14rem 0.42rem;
  border-radius: 0.375rem;
  border: 1px solid var(--border);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: max(12px, 0.8rem);
  font-weight: 700;
  white-space: nowrap;
}
.wt1-proto-ok {
  border-color: var(--success);
  color: var(--success);
  background: color-mix(in srgb, var(--success) 10%, transparent);
}
.wt1-proto-tie {
  border-color: var(--warning);
  color: var(--warning);
  background: color-mix(in srgb, var(--warning) 10%, transparent);
}
.wt1-proto-bad {
  border-color: var(--error);
  color: var(--error);
  background: color-mix(in srgb, var(--error) 10%, transparent);
}
.wt1-proto-note {
  display: block;
  margin-top: 0.18rem;
  font-size: max(12px, 0.75rem);
  line-height: 1.3;
  color: var(--muted-foreground);
}

/* Telemetry & Beam Rows */
.wt1-telemetry-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.25rem 0.55rem;
  border-radius: 0.45rem;
  border: 1px solid var(--card-border);
  background: var(--card);
}
.wt1-telemetry-k {
  color: var(--muted-foreground);
}
.wt1-telemetry-v {
  font-weight: 700;
  color: var(--foreground);
}
.wt1-beam-row {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  padding: 0.35rem 0.5rem;
  border-radius: 0.45rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  font-size: 0.82rem;
}
.wt1-beam-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.4rem;
}

/* Figures & SVGs */
.wt1-figure {
  margin: 0;
  border-radius: 0.75rem;
  border: 1px solid var(--card-border);
  background: var(--content);
  padding: 0.75rem;
  min-width: 0;
  max-width: 100%;
}
.wt1-figure-compact {
  padding: 0.6rem;
}
.wt1-figcaption {
  margin-top: 0.45rem;
  font-size: max(12px, 0.8rem);
  line-height: 1.4;
  color: var(--muted-foreground);
}
.wt1-svg-scroll {
  overflow-x: auto;
  overscroll-behavior-x: contain;
  -webkit-overflow-scrolling: touch;
  max-inline-size: 100%;
}
.wt1-svg {
  display: block;
  width: 100%;
  height: auto;
}
.wt1-svg-wide {
  min-width: 0;
  width: 100%;
}

.wt1-svg-fg { fill: var(--foreground); }
.wt1-svg-muted { fill: var(--muted-foreground); }
.wt1-svg-primary { fill: var(--primary); }
.wt1-svg-ok { fill: var(--success); }
.wt1-svg-warn { fill: var(--warning); }
.wt1-svg-bad { fill: var(--error); }
.wt1-svg-mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }

.wt1-svg-box-latent {
  fill: var(--card);
  stroke: var(--muted-foreground);
  stroke-width: 1.5;
  stroke-dasharray: 4 3;
}
.wt1-svg-box-muted {
  fill: var(--card);
  stroke: var(--border);
  stroke-width: 1.5;
}
.wt1-svg-box-focus {
  fill: color-mix(in srgb, var(--primary) 12%, var(--card));
  stroke: var(--primary);
  stroke-width: 1.75;
}
.wt1-svg-box-obs {
  fill: var(--sidebar);
  stroke: var(--border);
  stroke-width: 1.5;
}
.wt1-svg-box-obs-focus {
  fill: color-mix(in srgb, var(--primary) 10%, var(--card));
  stroke: var(--primary);
  stroke-width: 2;
}
.wt1-svg-box-ok {
  fill: color-mix(in srgb, var(--success) 12%, var(--card));
  stroke: var(--success);
  stroke-width: 1.5;
}
.wt1-svg-box-warn {
  fill: color-mix(in srgb, var(--warning) 12%, var(--card));
  stroke: var(--warning);
  stroke-width: 1.5;
}
.wt1-svg-box-bad {
  fill: color-mix(in srgb, var(--error) 12%, var(--card));
  stroke: var(--error);
  stroke-width: 1.5;
}

.wt1-svg-line-muted { stroke: var(--muted-foreground); stroke-width: 1.75; }
.wt1-svg-line-primary { stroke: var(--primary); stroke-width: 2.25; }
.wt1-svg-line-ok { stroke: var(--success); stroke-width: 2; }
.wt1-svg-line-warn { stroke: var(--warning); stroke-width: 2; }
.wt1-svg-line-bad { stroke: var(--error); stroke-width: 2; }

.wt1-svg-arrow-muted { fill: var(--muted-foreground); }
.wt1-svg-arrow-primary { fill: var(--primary); }
.wt1-svg-arrow-ok { fill: var(--success); }
.wt1-svg-arrow-bad { fill: var(--error); }

.wt1-svg-branch { fill: none; stroke: var(--border); stroke-width: 2; }
.wt1-svg-dot-obs { fill: var(--foreground); }
.wt1-svg-dot-known { fill: var(--success); stroke: var(--card); stroke-width: 1.5; }
.wt1-svg-dot-latent { fill: var(--card); stroke: var(--muted-foreground); stroke-width: 2; }
.wt1-svg-dot-active { fill: var(--primary); stroke: var(--card); stroke-width: 2; }
.wt1-svg-axis { stroke: var(--muted-foreground); stroke-width: 1.25; }
.wt1-svg-grid { stroke: var(--card-border); stroke-width: 1; stroke-dasharray: 3 3; }
.wt1-svg-bar-warn { fill: var(--warning); }
.wt1-svg-bar-primary { fill: var(--primary); }
.wt1-svg-bar-real { fill: var(--chart-3); }
.wt1-svg-bar-synth { fill: var(--chart-1); }

/* Native <details> Accordion */
.wt1-details {
  border-radius: 0.75rem;
  border: 1px solid var(--border);
  background: var(--content);
  overflow: hidden;
  min-width: 0;
  max-width: 100%;
}
.wt1-details-summary {
  list-style: none;
  display: flex;
  align-items: center;
  gap: 0.55rem;
  padding: 0.7rem 0.9rem;
  font-size: 0.86rem;
  font-weight: 700;
  color: var(--foreground);
  background: var(--card);
}
.wt1-details-summary::-webkit-details-marker { display: none; }
.wt1-details-summary:hover { background: var(--accent); }
.wt1-details-summary::before {
  content: "";
  inline-size: 0.6rem;
  block-size: 0.6rem;
  flex-shrink: 0;
  border-right: 2px solid currentColor;
  border-bottom: 2px solid currentColor;
  transform: rotate(-45deg);
  margin-right: 0.15rem;
}
.wt1-details-summary::after {
  content: "Expand";
  margin-left: auto;
  padding: 0.12rem 0.5rem;
  border-radius: 9999px;
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--primary);
  background: color-mix(in srgb, var(--primary) 10%, var(--card));
  border: 1px solid color-mix(in srgb, var(--primary) 35%, var(--border));
}
.wt1-details[open] > .wt1-details-summary::after {
  content: "Collapse";
}
.wt1-details[open] > .wt1-details-summary::before { transform: rotate(45deg); }
@media (prefers-reduced-motion: no-preference) {
  .wt1-details-summary::before { transition: transform 0.2s ease; }
}
.wt1-details-body {
  padding: 0.75rem;
  border-top: 1px solid var(--card-border);
}

/* Transition CTA Card */
.wt1-cta-card {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
  padding: 1rem;
  border-radius: 0.875rem;
  border: 2px solid var(--primary);
  background: color-mix(in srgb, var(--primary) 8%, var(--card));
}
.wt1-cta-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  padding: 0.8rem 1.15rem;
  border-radius: 0.625rem;
  border: 1px solid var(--primary);
  background: var(--primary);
  color: var(--primary-foreground);
  font-size: 0.94rem;
  font-weight: 700;
  text-align: center;
  transition: opacity 0.15s ease;
}
.wt1-cta-btn:hover { opacity: 0.92; }

/* Progressive scroll-entry reveal (always visible by default) */
.wt1-reveal { opacity: 1; }
@media (prefers-reduced-motion: no-preference) {
  @supports ((animation-timeline: view()) and (animation-range: entry)) {
    @keyframes wt1-entry-reveal {
      entry 0% { opacity: 0.25; transform: translateY(10px); }
      entry 35%, exit 0% { opacity: 1; transform: translateY(0); }
    }
    .wt1-reveal {
      animation: wt1-entry-reveal auto linear backwards;
      animation-timeline: view();
      animation-range: entry 0% entry 35%;
    }
  }
}
"""


def render_part1_js() -> str:
    """Return pure JS (without <script> tags) wiring all Part I interactive sandboxes."""
    payload = {
        "polyRows": _POLY_MINI_ROWS,
        "polyCorrs": _POLY_CORRESPONDENCES,
        "tools": _HARNESS_TOOLS,
        "asmWords": _ASSEMBLY_WORDS,
        "asmModes": _ASSEMBLY_MODES,
        "treeStages": _TREE_STAGES,
        "exhibits": _B10B_EXHIBITS,
        "conf": _CONFIDENCE_COMPARISON,
    }
    data_json = (
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    return (
        "(function initWalkthroughPart1() {\n"
        "  'use strict';\n"
        f"  const DATA = {data_json};\n"
        r"""
  const CHAO_DIGIT_MAP = { '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5' };

  function esc(val) {
    if (val === null || val === undefined) return '';
    return String(val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatChaoSup(escapedHtml) {
    if (!escapedHtml) return '';
    return String(escapedHtml).replace(/[¹²³⁴⁵]+/g, run => {
      let digits = '';
      for (let i = 0; i < run.length; i++) digits += CHAO_DIGIT_MAP[run[i]] || run[i];
      return '<sup class="chao-tone">' + digits + '</sup>';
    });
  }

  function escHtmlWithTones(val) {
    return formatChaoSup(esc(val));
  }

  function fmtInline(val) {
    return formatChaoSup(esc(val).replace(/`([^`]+)`/g, '<span class="font-mono">$1</span>'));
  }

  function run() {
    const root = document.getElementById('wt1-root');
    if (!root || root.dataset.wt1Bound === '1') return;
    root.dataset.wt1Bound = '1';

    // -----------------------------------------------------------------------
    // Ch 1: Polynesian Majority vs. Comparative Correspondence Sandbox
    // -----------------------------------------------------------------------
    let ch1Mode = 'majority';
    let ch1Corr = 's_debucc';

    function syncCh1() {
      root.querySelectorAll('[data-wt1-ch1-mode]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-ch1-mode') === ch1Mode ? 'true' : 'false');
      });
      root.querySelectorAll('[data-wt1-corr]').forEach(el => {
        const isHit = el.getAttribute('data-wt1-corr') === ch1Corr;
        el.setAttribute('aria-pressed', isHit ? 'true' : 'false');
        el.classList.toggle('wt1-seg-active', isHit);
      });

      const protoCol = root.querySelector('#wt1-ch1-proto-col');
      if (protoCol) {
        protoCol.textContent = ch1Mode === 'comparative'
          ? 'Comparative *Proto-Form'
          : 'Naive Majority Guess';
      }

      const rowByCid = {};
      (DATA.polyRows || []).forEach(r => { rowByCid[r.concept_id] = r; });

      root.querySelectorAll('#wt1-ch1-table .wt1-proto-cell').forEach(cell => {
        const cid = cell.getAttribute('data-wt1-concept');
        const row = rowByCid[cid];
        if (!row) return;
        if (ch1Mode === 'comparative') {
          cell.innerHTML =
            '<span class="wt1-proto-chip wt1-proto-ok">' + escHtmlWithTones(row.gold_ppn) + '</span>' +
            '<span class="wt1-proto-note">' + escHtmlWithTones(row.comp_tag) + '</span>';
        } else {
          const v = row.majority_verdict;
          const vCls = v === 'ok_coincidental' ? 'wt1-proto-ok' : (v === 'tie' ? 'wt1-proto-tie' : 'wt1-proto-bad');
          cell.innerHTML =
            '<span class="wt1-proto-chip ' + vCls + '">' + escHtmlWithTones(row.majority_guess) + '</span>' +
            '<span class="wt1-proto-note">' + escHtmlWithTones(row.majority_tag) + '</span>';
        }
      });

      const info = (DATA.polyCorrs && DATA.polyCorrs[ch1Corr]) || null;
      if (info) {
        const vecEl = root.querySelector('#wt1-ch1-corr-vec');
        const lblEl = root.querySelector('#wt1-ch1-corr-label');
        const trapEl = root.querySelector('#wt1-ch1-trap');
        const ruleEl = root.querySelector('#wt1-ch1-rule');
        const bodyEl = root.querySelector('#wt1-ch1-corr-body');
        if (vecEl) vecEl.textContent = info.vector + ' \u2192 ' + info.proto;
        if (lblEl) lblEl.textContent = info.label;
        if (trapEl) trapEl.textContent = info.trap_chip;
        if (ruleEl) ruleEl.textContent = info.rule_chip;
        if (bodyEl) bodyEl.textContent = info.caption;
      }
    }

    root.querySelectorAll('[data-wt1-ch1-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        ch1Mode = btn.getAttribute('data-wt1-ch1-mode') || 'majority';
        syncCh1();
      });
    });
    root.querySelectorAll('[data-wt1-corr]').forEach(el => {
      el.addEventListener('click', () => {
        ch1Corr = el.getAttribute('data-wt1-corr') || 's_debucc';
        syncCh1();
      });
    });
    syncCh1();

    // -----------------------------------------------------------------------
    // Ch 3: Within-Family Supervised vs. True Unsupervised Frontier
    // -----------------------------------------------------------------------
    let ch3Mode = 'supervised';
    function syncCh3() {
      root.querySelectorAll('[data-wt1-ch3-mode]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-ch3-mode') === ch3Mode ? 'true' : 'false');
      });
      const isSup = ch3Mode === 'supervised';
      ['#wt1-ch3-n-marq', '#wt1-ch3-n-nuc', '#wt1-ch3-n-tong', '#wt1-ch3-n-root'].forEach(sel => {
        const dot = root.querySelector(sel);
        if (!dot) return;
        dot.classList.toggle('wt1-svg-dot-known', isSup);
        dot.classList.toggle('wt1-svg-dot-latent', !isSup);
      });
      const rootLbl = root.querySelector('#wt1-ch3-root-lbl');
      if (rootLbl) {
        rootLbl.textContent = isSup ? 'Gold Given — Circular!' : '? Unknown — Tips Only';
        rootLbl.classList.toggle('wt1-svg-ok', isSup);
        rootLbl.classList.toggle('wt1-svg-primary', !isSup);
      }
      const badgeEl = root.querySelector('#wt1-ch3-badge');
      const formulaEl = root.querySelector('#wt1-ch3-formula');
      const descEl = root.querySelector('#wt1-ch3-desc');
      if (badgeEl) {
        badgeEl.className = 'wt1-badge ' + (isSup ? 'wt1-badge-warning' : 'wt1-badge-primary');
        badgeEl.textContent = isSup ? 'CIRCULAR FOR DISCOVERY' : 'TRUE DISCOVERY FRONTIER';
      }
      if (formulaEl) {
        formulaEl.textContent = isSup
          ? 'Train: 80% Gold (x, y*) \u2192 Test: 20%'
          : 'Input: (x\u2081..\u2096, Tree) \u00b7 Gold y*: 0';
      }
      if (descEl) {
        descEl.textContent = isSup
          ? 'Hundreds of solved proto-words already exist before training begins.'
          : 'Zero ancestral labels exist—every internal node and root is unobserved.';
      }
    }
    root.querySelectorAll('[data-wt1-ch3-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        ch3Mode = btn.getAttribute('data-wt1-ch3-mode') || 'supervised';
        syncCh3();
      });
    });
    syncCh3();

    // -----------------------------------------------------------------------
    // Ch 4A: Harness Tool Explorer
    // -----------------------------------------------------------------------
    let ch4Tool = 'summarize_correspondences';
    function syncTool() {
      root.querySelectorAll('[data-wt1-tool]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-tool') === ch4Tool ? 'true' : 'false');
      });
      const t = (DATA.tools && DATA.tools[ch4Tool]) || null;
      if (!t) return;
      const svgLbl = root.querySelector('#wt1-svg-active-tool');
      const nameEl = root.querySelector('#wt1-tool-name');
      const roleEl = root.querySelector('#wt1-tool-role');
      const inLbl = root.querySelector('#wt1-tool-in-lbl');
      const inChips = root.querySelector('#wt1-tool-in-chips');
      const opEl = root.querySelector('#wt1-tool-op');
      const outLbl = root.querySelector('#wt1-tool-out-lbl');
      const outChips = root.querySelector('#wt1-tool-out-chips');
      const capEl = root.querySelector('#wt1-tool-caption');

      if (svgLbl) svgLbl.textContent = t.step + ' \u00b7 ' + t.title;
      root.querySelectorAll('[data-wt1-rail]').forEach(box => {
        const hit = box.getAttribute('data-wt1-rail') === ch4Tool;
        box.setAttribute('class', (hit ? 'wt1-svg-box-focus' : 'wt1-svg-box-muted') + ' wt1-svg-clickable');
      });
      root.querySelectorAll('[data-wt1-rail-txt]').forEach(txt => {
        const hit = txt.getAttribute('data-wt1-rail-txt') === ch4Tool;
        txt.setAttribute('class', (hit ? 'wt1-svg-primary' : 'wt1-svg-muted') + ' wt1-svg-clickable');
        txt.setAttribute('font-weight', hit ? '700' : '600');
      });
      if (nameEl) nameEl.textContent = t.title;
      if (roleEl) roleEl.textContent = t.role;
      if (inLbl) inLbl.textContent = 'Input: ' + t.in_label;
      if (inChips) inChips.innerHTML = (t.in_chips || []).map(c => '<span class="wt1-mini-chip font-mono">' + escHtmlWithTones(c) + '</span>').join('');
      if (opEl) opEl.textContent = t.op_label;
      if (outLbl) outLbl.textContent = 'Output: ' + t.out_label;
      if (outChips) outChips.innerHTML = (t.out_chips || []).map(c => '<span class="wt1-mini-chip wt1-mini-chip-ok font-mono">' + escHtmlWithTones(c) + '</span>').join('');
      if (capEl) capEl.innerHTML = fmtInline(t.caption);
    }
    root.querySelectorAll('[data-wt1-tool]').forEach(btn => {
      btn.addEventListener('click', () => {
        ch4Tool = btn.getAttribute('data-wt1-tool') || 'summarize_correspondences';
        syncTool();
      });
    });
    root.querySelectorAll('[data-wt1-rail], [data-wt1-rail-txt]').forEach(el => {
      const pick = () => {
        ch4Tool = el.getAttribute('data-wt1-rail') || el.getAttribute('data-wt1-rail-txt') || 'summarize_correspondences';
        syncTool();
      };
      el.addEventListener('click', pick);
      el.addEventListener('keydown', ev => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          pick();
        }
      });
    });

    // -----------------------------------------------------------------------
    // Ch 4B: Rule-Committed Assembler vs. Direct Hallucination
    // -----------------------------------------------------------------------
    let asmMode = 'conditioned';
    function syncAsm() {
      root.querySelectorAll('[data-wt1-asm-mode]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-asm-mode') === asmMode ? 'true' : 'false');
      });
      const m = (DATA.asmModes && DATA.asmModes[asmMode]) || null;
      if (!m) return;
      const badgeEl = root.querySelector('#wt1-asm-badge');
      const guardEl = root.querySelector('#wt1-asm-guard');
      const regTxt = root.querySelector('#wt1-asm-reg-txt');
      const regBar = root.querySelector('#wt1-asm-reg-bar');
      const unaccTxt = root.querySelector('#wt1-asm-unacc-txt');
      const unaccBar = root.querySelector('#wt1-asm-unacc-bar');
      const sumEl = root.querySelector('#wt1-asm-summary');
      const rulesEl = root.querySelector('#wt1-asm-rules');
      const tbodyEl = root.querySelector('#wt1-asm-tbody');

      if (badgeEl) {
        badgeEl.className = 'wt1-badge wt1-badge-' + (m.badge_tone || 'primary');
        badgeEl.textContent = m.badge;
      }
      if (guardEl) guardEl.textContent = m.vowel_flag;
      if (regTxt) regTxt.textContent = m.reg_text;
      if (regBar) {
        regBar.style.width = m.reg_pct + '%';
        regBar.className = 'wt1-bar-fill ' + (m.reg_pct === 100 ? (m.badge_tone === 'warning' ? 'wt1-bar-warn' : 'wt1-bar-ok') : 'wt1-bar-bad');
      }
      if (unaccTxt) unaccTxt.textContent = m.unacc_text;
      if (unaccBar) {
        unaccBar.style.width = m.unacc_pct + '%';
        unaccBar.className = 'wt1-bar-fill ' + (m.unacc_pct === 0 ? 'wt1-bar-ok' : 'wt1-bar-bad');
      }
      if (sumEl) sumEl.textContent = m.summary;
      if (rulesEl) {
        rulesEl.innerHTML = (m.rules || []).map(r => '<span class="wt1-mini-chip font-mono">' + esc(r) + '</span>').join('');
      }
      if (tbodyEl) {
        const renderSlots = tokens => {
          return '<div class="wt1-seg-row">' + (tokens || []).map(it => {
            const k = it.k || 'plain';
            return '<span class="wt1-slot wt1-slot-' + esc(k) + '">' + esc(it.t) + '</span>';
          }).join('') + '</div>';
        };
        const words = DATA.asmWords || [];
        const outs = m.outputs || [];
        tbodyEl.innerHTML = words.map((w, i) => {
          const o = outs[i] || { top1: '—', lnp: 'n/a', flag: '—', ok: false };
          const chipCls = o.ok ? 'wt1-proto-ok' : (m.badge_tone === 'warning' ? 'wt1-proto-tie' : 'wt1-proto-bad');
          return (
            '<tr>' +
            '<th scope="row"><span class="wt1-gloss">' + esc(w.gloss) + '</span> <span class="wt1-cid">' + esc(w.id) + '</span></th>' +
            '<td>' + renderSlots(w.lang_a) + '</td>' +
            '<td>' + renderSlots(w.lang_b) + '</td>' +
            '<td>' + renderSlots(w.lang_c) + '</td>' +
            '<td><span class="wt1-proto-chip ' + chipCls + '">' + esc(o.top1) + '</span></td>' +
            '<td class="font-mono">' + esc(o.lnp) + '</td>' +
            '<td class="text-xs wt1-muted">' + esc(o.flag) + '</td>' +
            '</tr>'
          );
        }).join('');
      }
    }
    root.querySelectorAll('[data-wt1-asm-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        asmMode = btn.getAttribute('data-wt1-asm-mode') || 'conditioned';
        syncAsm();
      });
    });

    // -----------------------------------------------------------------------
    // Ch 4C: Bottom-Up Tree Traversal Stepper
    // -----------------------------------------------------------------------
    let treeStage = 'stage1';
    function syncTree() {
      root.querySelectorAll('[data-wt1-tree-stage]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-tree-stage') === treeStage ? 'true' : 'false');
      });
      const st = (DATA.treeStages && DATA.treeStages[treeStage]) || null;
      if (!st) return;

      const activeSet = new Set(st.active_nodes || []);
      const childSet = new Set(st.children || []);
      const outgroupSet = new Set(st.outgroups || []);
      root.querySelectorAll('[data-wt1-tree-dot]').forEach(dot => {
        const nid = dot.getAttribute('data-wt1-tree-dot');
        dot.classList.remove('wt1-svg-dot-active', 'wt1-svg-dot-known', 'wt1-svg-dot-latent', 'wt1-svg-dot-obs');
        if (activeSet.has(nid)) {
          dot.classList.add('wt1-svg-dot-active');
        } else if (childSet.has(nid)) {
          dot.classList.add('wt1-svg-dot-known');
        } else if (outgroupSet.has(nid)) {
          dot.classList.add('wt1-svg-dot-obs');
        } else {
          dot.classList.add('wt1-svg-dot-latent');
        }
      });
      root.querySelectorAll('[data-wt1-tree-node]').forEach(lbl => {
        const nid = lbl.getAttribute('data-wt1-tree-node');
        lbl.classList.remove('wt1-svg-primary', 'wt1-svg-fg', 'wt1-svg-muted');
        if (activeSet.has(nid) || childSet.has(nid)) {
          lbl.classList.add('wt1-svg-primary');
        } else if (outgroupSet.has(nid)) {
          lbl.classList.add('wt1-svg-fg');
        } else {
          lbl.classList.add('wt1-svg-muted');
        }
      });

      const headEl = root.querySelector('#wt1-tree-headline');
      const detEl = root.querySelector('#wt1-tree-detail');
      const beamEl = root.querySelector('#wt1-tree-beam');
      const isoEl = root.querySelector('#wt1-tree-iso');
      if (headEl) headEl.innerHTML = fmtInline(st.headline);
      if (detEl) detEl.innerHTML = fmtInline(st.detail);
      if (beamEl) {
        beamEl.innerHTML = (st.beam || []).map(b => (
          '<div class="wt1-beam-row">' +
          '<div class="wt1-beam-top"><span class="font-mono font-bold">' + esc(b.cand) + '</span>' +
          '<span class="font-mono text-xs wt1-muted">P=' + esc(b.prob) + ' \u00b7 ln=' + esc(b.lnp) + '</span></div>' +
          '<div class="wt1-bar-track"><div class="wt1-bar-fill" style="width:' + Number(b.pct || 0) + '%"></div></div>' +
          '</div>'
        )).join('');
      }
      if (isoEl) {
        isoEl.innerHTML = (st.scope_chips || []).map(c => '<span class="wt1-mini-chip">' + fmtInline(c) + '</span>').join('');
      }
    }
    root.querySelectorAll('[data-wt1-tree-stage]').forEach(btn => {
      btn.addEventListener('click', () => {
        treeStage = btn.getAttribute('data-wt1-tree-stage') || 'stage1';
        syncTree();
      });
    });
    syncTree();

    // -----------------------------------------------------------------------
    // Ch 5: B10b Leakage Exhibits & Confidence Calibration Plot
    // -----------------------------------------------------------------------
    let activeExhibit = 'ppn_longo';
    function syncExhibit() {
      root.querySelectorAll('[data-wt1-exhibit]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-exhibit') === activeExhibit ? 'true' : 'false');
      });
      const ex = (DATA.exhibits && DATA.exhibits[activeExhibit]) || null;
      if (!ex) return;
      const tagEl = root.querySelector('#wt1-ex-tag');
      const scopeEl = root.querySelector('#wt1-ex-scope');
      const inEl = root.querySelector('#wt1-ex-in');
      const leakEl = root.querySelector('#wt1-ex-leak');
      const expEl = root.querySelector('#wt1-ex-exp');
      if (tagEl) tagEl.textContent = ex.defect_tag;
      if (scopeEl) scopeEl.textContent = ex.scope;
      if (inEl) inEl.textContent = ex.input_box;
      if (leakEl) leakEl.textContent = ex.leaked_box;
      if (expEl) expEl.innerHTML = fmtInline(ex.caption);
    }
    root.querySelectorAll('[data-wt1-exhibit]').forEach(btn => {
      btn.addEventListener('click', () => {
        activeExhibit = btn.getAttribute('data-wt1-exhibit') || 'ppn_longo';
        syncExhibit();
      });
    });

    let activeConf = 'b10b_vs_r04';
    function renderConfSvg() {
      root.querySelectorAll('[data-wt1-conf]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-conf') === activeConf ? 'true' : 'false');
      });
      const cfg = (DATA.conf && DATA.conf[activeConf]) || null;
      const svg = root.querySelector('#wt1-ch5b-svg');
      if (!cfg || !svg) return;

      const capEl = root.querySelector('#wt1-ch5b-cap-text');
      const footEl = root.querySelector('#wt1-ch5b-footnote');
      if (capEl) capEl.innerHTML = fmtInline(cfg.caption);
      if (footEl) footEl.innerHTML = fmtInline(cfg.footnote);

      const baseY = 192;
      const maxH = 118;
      const yOf = pct => baseY - (Math.min(80, pct) / 80) * maxH;
      let inner = '<title id="wt1-ch5b-svg-title">Confidence bin shares comparing B10b real families against blind synthetic benchmarks</title>';

      inner += '<rect x="56" y="10" width="12" height="12" rx="2" class="wt1-svg-bar-real" />';
      inner += '<text x="74" y="21" font-size="12" font-weight="600" class="wt1-svg-fg">B10b Real Families (Burmish + Polynesian, N=1,640)</text>';
      inner += '<rect x="56" y="30" width="12" height="12" rx="2" class="wt1-svg-bar-synth" />';
      inner += '<text x="74" y="41" font-size="12" font-weight="600" class="wt1-svg-fg">' + esc(cfg.series_b_name) + '</text>';

      [0, 20, 40, 60, 80].forEach(tick => {
        const y = yOf(tick);
        inner += '<line x1="52" y1="' + y.toFixed(1) + '" x2="538" y2="' + y.toFixed(1) + '" class="' + (tick === 0 ? 'wt1-svg-axis' : 'wt1-svg-grid') + '" />';
        inner += '<text x="46" y="' + (y + 4).toFixed(1) + '" text-anchor="end" font-size="12" class="wt1-svg-muted">' + tick + '%</text>';
      });

      const bins = cfg.bins || [];
      const groupW = 94;
      const barW = 26;
      const barGap = 14;
      bins.forEach((b, i) => {
        const gx = 66 + i * groupW;
        const rH = (Math.min(80, b.real_pct) / 80) * maxH;
        const sH = (Math.min(80, b.synth_pct) / 80) * maxH;
        const rY = baseY - rH;
        const sY = baseY - sH;

        inner += '<rect x="' + gx + '" y="' + rY.toFixed(1) + '" width="' + barW + '" height="' + Math.max(1.5, rH).toFixed(1) + '" rx="3" class="wt1-svg-bar-real" />';
        inner += '<text x="' + (gx + barW / 2) + '" y="' + (rY - 5).toFixed(1) + '" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">' + (b.real_pct > 0 ? b.real_pct.toFixed(1) + '%' : '0%') + '</text>';

        inner += '<rect x="' + (gx + barW + barGap) + '" y="' + sY.toFixed(1) + '" width="' + barW + '" height="' + Math.max(1.5, sH).toFixed(1) + '" rx="3" class="wt1-svg-bar-synth" />';
        inner += '<text x="' + (gx + barW + barGap + barW / 2) + '" y="' + (sY - 5).toFixed(1) + '" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-fg">' + (b.synth_pct > 0 ? b.synth_pct.toFixed(1) + '%' : '0%') + '</text>';

        inner += '<text x="' + (gx + barW + barGap / 2) + '" y="' + (baseY + 18) + '" text-anchor="middle" font-size="12" font-weight="600" class="wt1-svg-fg wt1-svg-mono">' + esc(b.bin) + '</text>';
      });
      inner += '<text x="295" y="236" text-anchor="middle" font-size="12" class="wt1-svg-muted">Committed Confidence Scalar Bin (B10b collapses ≥ 0.90)</text>';
      svg.innerHTML = inner;
    }
    root.querySelectorAll('[data-wt1-conf]').forEach(btn => {
      btn.addEventListener('click', () => {
        activeConf = btn.getAttribute('data-wt1-conf') || 'b10b_vs_r04';
        renderConfSvg();
      });
    });
    renderConfSvg();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', run);
  } else {
    run();
  }
})();
"""
    )


__all__ = [
    "PART1_CHAPTERS",
    "get_part1_chapters",
    "render_part1_css",
    "render_part1_html",
    "render_part1_js",
]
