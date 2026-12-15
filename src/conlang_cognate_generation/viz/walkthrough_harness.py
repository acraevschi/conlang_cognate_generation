"""Part I walkthrough renderer: Reconstructing Unwritten Ancestors — The Unsupervised LLM Harness.

Self-contained scrollytelling module for historical and quantitative linguists.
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
        "title": "The Comparative Method: Why Regularity Beats Surface Similarity",
    },
    {
        "id": "wt1-ch2",
        "number": "02",
        "short_label": "The Hard Problem",
        "title": "Why Automating It Is Hard (And What Supervised Neural Models Achieved)",
    },
    {
        "id": "wt1-ch3",
        "number": "03",
        "short_label": "Supervised Catch-22",
        "title": "The Supervised Catch-22: Accurate Where We Don't Need It",
    },
    {
        "id": "wt1-ch4",
        "number": "04",
        "short_label": "LLM + Harness",
        "title": "The Unsupervised LLM + Deterministic Harness",
    },
    {
        "id": "wt1-ch5",
        "number": "05",
        "short_label": "Contamination Trap",
        "title": "The Pretraining Contamination Trap (And Why We Needed SynthPhylo)",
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
        "majority_guess": "*f a l e",
        "majority_verdict": "ok_coincidental",
        "majority_note": "3/4 daughters keep f and l, so majority agrees here by luck.",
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
        "majority_guess": "*a [f / h] i",
        "majority_verdict": "tie",
        "majority_note": "2-vs-2 split (f, f, h, h): majority vote cannot separate *f from *h.",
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
        "majority_guess": "*i h u",
        "majority_verdict": "wrong",
        "majority_note": "3 of 4 daughters (75%) innovated *s > h; naive majority picks *ihu and loses!",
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
        "majority_guess": "*[k / ʔ] u t u",
        "majority_verdict": "tie",
        "majority_note": "2-vs-2 tie on onset (k, ʔ, k, ʔ), plus Hawaiian shifted *t > k in slot 3!",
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
        "majority_guess": "*[fe/faʔa+] l o ŋ o",
        "majority_verdict": "wrong",
        "majority_note": "Majority votes l (2/4) and chokes on misaligned causative prefixes fe+ / faʔa+ / hoʔo+.",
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
        "majority_trap": "Majority vote picks *h (3 vs. 1), yielding wrong *ihu for NOSE.",
        "comparative_logic": (
            "Although 3 of 4 languages have h, the correspondence vector (h, s, h, h) is distinct "
            "from both (f, f, f, h) in HOUSE and (f, f, h, h) in FIRE. Typologically, debuccalization "
            "*s > h occurs repeatedly across languages, whereas spontaneous s-fortition h > s in "
            "a single daughter (Samoan) is rare."
        ),
    },
    "f_initial": {
        "vector": "(f, f, f, h)",
        "proto": "*f",
        "label": "Labial Fricative Retention (*f > h in Hawaiian)",
        "majority_trap": "Coincidentally gets *f right on HOUSE, but cannot link it to FIRE.",
        "comparative_logic": (
            "Tongan, Samoan, and Maori preserve f before low vowel a (fale), while Hawaiian "
            "lenited *f > h unconditionally (hale). Compare directly with (f, f, h, h) in FIRE."
        ),
    },
    "f_before_i": {
        "vector": "(f, f, h, h)",
        "proto": "*f / _ {i, o, u}",
        "label": "Conditioned Split in Maori (*f > h before i, o, u)",
        "majority_trap": "2-vs-2 tie (f, f, h, h) leaves majority vote unable to decide.",
        "comparative_logic": (
            "Maori keeps f before a, e (fare, fetuː) and shifts *f > h before i, o, u (ahi, niho). "
            "Both (f, f, f, h) and (f, f, h, h) belong to the same proto-phoneme *f once "
            "complementary vowel conditioning is accounted for."
        ),
    },
    "k_glottal": {
        "vector": "(k, ʔ, k, ʔ)",
        "proto": "*k",
        "label": "Velar Stop Debuccalization (*k > ʔ)",
        "majority_trap": "Exact 2-vs-2 tie; majority vote flips a coin.",
        "comparative_logic": (
            "Samoan and Hawaiian regularly shift *k > ʔ (ʔutu, ʔuku). Because *k > ʔ is an "
            "asymmetric lenition pathway (glottal stop rarely reconstructs back to velar k "
            "independently in Tongan and Maori), the column resolves cleanly to *k."
        ),
    },
    "t_shift": {
        "vector": "(t, t, t, k)",
        "proto": "*t",
        "label": "Drag-Chain Shift (*t > k in Hawaiian)",
        "majority_trap": "A naive segment matcher mistakes Hawaiian final k for *k.",
        "comparative_logic": (
            "After Hawaiian emptied its *k slot via *k > ʔ, *t shifted into k (ʔuku < *kutu). "
            "Position-aligned correspondence vectors keep slot-3 (t, t, t, k) -> *t cleanly "
            "separated from slot-1 (k, ʔ, k, ʔ) -> *k."
        ),
    },
    "l_medial": {
        "vector": "(l, l, r, l)",
        "proto": "*l",
        "label": "Lateral Liquid (*l > r in Maori)",
        "majority_trap": "Cannot distinguish *l from *r in HEAR when looking word-by-word.",
        "comparative_logic": (
            "In HOUSE, Tongan, Samoan, and Hawaiian have l while Maori has r: vector (l, l, r, l) "
            "maps to *l, contrasting directly with HEAR's onset vector (n, l, r, l) -> *r."
        ),
    },
    "r_liquid": {
        "vector": "(n, l, r, l)",
        "proto": "*r",
        "label": "Rhotic Merger (*r > l in Samoan/Hawaiian; n in Tongan)",
        "majority_trap": "Majority votes *l (2 of 4), masking the *l vs. *r contrast.",
        "comparative_logic": (
            "Notice the clean contrast with HOUSE: Tongan n + Samoan l + Maori r + Hawaiian l "
            "is a distinct vector from (l, l, r, l), recovering Proto-Polynesian *r (*roŋo) in "
            "this dataset—which becomes our key diagnostic clue in Chapter 5."
        ),
    },
    "ng_nasal": {
        "vector": "(ŋ, ŋ, ŋ, n)",
        "proto": "*ŋ",
        "label": "Velar Nasal Fronting (*ŋ > n in Hawaiian)",
        "majority_trap": "Consistent in HEAR, but splits across PERSON (taŋata / kanaka).",
        "comparative_logic": (
            "Tongan, Samoan, and Maori preserve velar nasal ŋ while Hawaiian systematically "
            "fronts *ŋ > n across the lexicon (lono, kanaka)."
        ),
    },
    "prefix_seam": {
        "vector": "(fe+, faʔa+, Ø, hoʔo+)",
        "proto": "Ø (peripheral affix)",
        "label": "Outer Causative Prefix Seam (+ Boundary)",
        "majority_trap": "Unstripped prefixes shift alignment indices and pollute root reconstruction.",
        "comparative_logic": (
            "Only 3 of 4 languages carry the causative prefix before the stem in HEAR (Maori "
            "retains simplex roŋo). Stripping material left of the + boundary aligns the shared "
            "root (n/l/r, o, ŋ/n, o) identically across all 4 daughters."
        ),
    },
}

# 4B. Harness tools data (exact repository names & verified payloads)
_HARNESS_TOOLS: dict[str, dict[str, str]] = {
    "summarize_correspondences": {
        "title": "summarize_correspondences",
        "role": "Statistical Correspondence & Conditioning Screener",
        "plain_english": (
            "Tabulates every aligned segment vector across the active children, assigns deterministic "
            "IDs (`csu-*` per word unit, `csp-*` across the whole lexicon), and runs two-sided Fisher "
            "exact tests (alpha = 0.05) over single tokens and 19 built-in IPA natural classes to spot "
            "statistically significant conditioned splits."
        ),
        "why_harness": (
            "An LLM browsing raw wordlists easily misses subtle distributional splits or hallucinates "
            "counts. Here, support counts and exact p-values are computed deterministically."
        ),
        "preview": (
            '{\n'
            '  "count_semantics": "independent-etyma-v1",\n'
            '  "sets": [\n'
            '    {"set_id": "csp-8a1f...", "segments": ["k", "tʃ", "k"], "etymon_count": 3, "right_ctx": ["i", "e"]},\n'
            '    {"set_id": "csp-4b2c...", "segments": ["k", "k", "k"], "etymon_count": 2, "right_ctx": ["a", "u"]}\n'
            '  ],\n'
            '  "context_association_pairs": [\n'
            '    {"left": "csp-8a1f...", "right": "csp-4b2c...", "side": "right", "context": "$FRONT_VOWEL", "fisher_exact_p": 0.0476}\n'
            '  ]\n'
            '}'
        ),
    },
    "get_alignments": {
        "title": "get_alignments & segment_morphemes",
        "role": "Multi-Way Alignment & Boundary Overlay Tools",
        "plain_english": (
            "Inspects exact column-by-column alignments across daughter forms (including top-1 or "
            "child beam rank-k candidates) and lets the analyst create non-destructive morpheme-boundary "
            "overlays (`seg-*`) or alignment overrides (`aln-*`) when an affix masks a stem."
        ),
        "why_harness": (
            "Instead of silently dropping awkward prefixes or editing strings in prose, every split "
            "or realignment is recorded as an immutable overlay ID attached to the session."
        ),
        "preview": (
            '{\n'
            '  "segmentation_overlay_id": "seg-91d4a...",\n'
            '  "evidence_columns": [\n'
            '    {"col": 0, "tokens": ["m", "Ø", "Ø"], "role": "prefix"},\n'
            '    {"col": 1, "tokens": ["-", "Ø", "Ø"], "role": "boundary"},\n'
            '    {"col": 2, "tokens": ["p", "f", "p"], "role": "root"},\n'
            '    {"col": 3, "tokens": ["i", "i", "i"], "role": "root"}\n'
            '  ]\n'
            '}'
        ),
    },
    "polarize": {
        "title": "polarize",
        "role": "Scoped Outgroup Witness Lookup",
        "plain_english": (
            "Given a candidate correspondence tuple like (h, s, h) inside an internal clade, looks up "
            "homologous columns in available outgroups (such as Tongic or Samoan when reconstructing "
            "Central-Eastern Polynesian) and reports observed vs. reconstructed witness frequencies."
        ),
        "why_harness": (
            "The harness retrieves outgroup witnesses safely within the node's permitted tree scope "
            "and explicitly refuses to auto-decide polarity—forcing the LLM to justify directionality."
        ),
        "preview": (
            '{\n'
            '  "child_ids": ["marquesic", "tahitic"],\n'
            '  "correspondence": ["h", "h"],\n'
            '  "columns_matched": 3,\n'
            '  "candidates": [\n'
            '    {"segment": "s", "observed_node_ids": ["Samoan", "EastFutuna"]},\n'
            '    {"segment": "h", "observed_node_ids": ["Tongan", "EastUvea"]}\n'
            '  ],\n'
            '  "note": "Outgroup lookup only; polarity remains an explicit model judgment."\n'
            '}'
        ),
    },
    "test_proto_assembly": {
        "title": "test_proto_assembly",
        "role": "Dry-Run Neogrammarian Compiler & Guardrail Check",
        "plain_english": (
            "Compiles the LLM's proposed correspondence commitments and P2-Slim conditioned rules over "
            "every aligned cognate set, checks the >5% unaccounted-column guard (`residue_policy='drop'`), "
            "solves Strict Elsewhere precedence, and returns an immutable `hyp-*` snapshot handle."
        ),
        "why_harness": (
            "Tests whether the proposed rule system actually reconstructs the lexicon without blowing "
            "the 5% residue budget before anything can be committed."
        ),
        "preview": (
            '{\n'
            '  "hypothesis_id": "hyp-7f3a91c2...",\n'
            '  "executable": true,\n'
            '  "commit_ready": true,\n'
            '  "unaccounted_column_rate": 0.0,\n'
            '  "missing_commit_requirements": [],\n'
            '  "sample_assembly": {\n'
            '    "w02": [{"proto": "*k i m u", "log_score": 0.0, "prob": 1.0}],\n'
            '    "w05": [\n'
            '      {"proto": "*p i k i",   "log_score": -0.6931, "prob": 0.5},\n'
            '      {"proto": "*m - p i k i", "log_score": -0.6931, "prob": 0.5}\n'
            '    ]\n'
            '  }\n'
            '}'
        ),
    },
    "commit_reconstruction": {
        "title": "commit_reconstruction",
        "role": "Verified Node Commit & Beam Seal",
        "plain_english": (
            "Accepts a verified `hyp-*` handle, checks cryptographic digest parity against the active "
            "node's evidence revision, rejects commits if `commit_ready` is False, and seals the "
            "normalized top-k proto-beam (`ln p <= 0`) to pass upward to the parent node."
        ),
        "why_harness": (
            "Prevents hand-wavy final answers: no proto-form can enter the tree unless it compiled "
            "cleanly from explicit, auditable rules."
        ),
        "preview": (
            '{\n'
            '  "status": "committed",\n'
            '  "node_id": "internal_n1",\n'
            '  "hypothesis_id": "hyp-7f3a91c2...",\n'
            '  "beam_candidates_total": 6,\n'
            '  "max_log_score": 0.0,\n'
            '  "commit_ready": true\n'
            '}'
        ),
    },
}

# 4C. Interactive Rule-Assembly Sandbox (5 blind items modeled on R04/R06 DSL)
_ASSEMBLY_WORDS: tuple[dict[str, str], ...] = (
    {"id": "w01", "gloss": "WATER", "lang_a": "p i k a", "lang_b": "f i k a", "lang_c": "p i k a", "true_proto": "*p i k a"},
    {"id": "w02", "gloss": "ASH", "lang_a": "k i m u", "lang_b": "tʃ i m u", "lang_c": "k i m u", "true_proto": "*k i m u"},
    {"id": "w03", "gloss": "LEAF", "lang_a": "k e l a", "lang_b": "tʃ e l a", "lang_c": "k e r a", "true_proto": "*k e l a"},
    {"id": "w04", "gloss": "STONE", "lang_a": "k a p u", "lang_b": "k a f u", "lang_c": "k a p u", "true_proto": "*k a p u"},
    {"id": "w05", "gloss": "HEAR", "lang_a": "m - p i k i", "lang_b": "f i tʃ i", "lang_c": "p i k i", "true_proto": "*p i k i"},
)

_ASSEMBLY_MODES: dict[str, dict[str, Any]] = {
    "conditioned": {
        "label": "1. Conditioned Split (_ {i, e})",
        "badge": "COMMIT READY",
        "badge_tone": "success",
        "unaccounted_rate": "0.0% (0 / 22 cols)",
        "guard_status": "PASS (<= 5.0% limit)",
        "traceability": "100% Rule-Bound · Strict Elsewhere + P3 Cladistic Tie",
        "summary": (
            "A P2-Slim conditioned rule resolves (k, tʃ, k) -> *k strictly before $FRONT_VOWEL {i, e} "
            "(Fisher p = 0.048), while unconditioned (k, k, k) -> *k applies elsewhere. P3 peripheral "
            "handling splits the single-witness m- prefix 0.50 / 0.50 (unaffixed stem wins rank 1)."
        ),
        "rules": [
            "csp-01: (p, f, p) -> *p  [conf=0.95, unconditioned]",
            "csu-02: (k, tʃ, k) -> *k / _ {i, e}  [conf=0.95, P2-Slim, p=0.048]",
            "csu-03: (k, k, k) -> *k  [conf=1.00, Strict Elsewhere]",
            "csu-04: (l, l, r) -> *l  [conf=0.90, unconditioned]",
            "pspan-05: (m -, Ø, Ø) -> P3 cladistic_tie [0.5000 / 0.5000]",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w02", "top1": "*k i m u", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w03", "top1": "*k e l a", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w04", "top1": "*k a p u", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w05", "top1": "*p i k i", "lnp": "-0.69", "alt": "*m - p i k i (ln p = -0.69)", "ok": True},
        ],
    },
    "unconditioned_drop": {
        "label": "2. Unconditioned Merger (Omit {i, e})",
        "badge": "BLOCKED BY GUARD",
        "badge_tone": "error",
        "unaccounted_rate": "13.6% (3 / 22 cols)",
        "guard_status": "FAIL: excessive-unaccounted-residue-drop (> 5.0%)",
        "traceability": "Blocked at test_proto_assembly (commit_ready = False)",
        "summary": (
            "Without a conditioning environment, (k, tʃ, k) cannot share a rule with (k, k, k). "
            "Leaving those 3 columns uncommitted under residue_policy='drop' drives unaccounted "
            "columns to 13.6%, tripping the >5% guard and blocking commit_reconstruction."
        ),
        "rules": [
            "csp-01: (p, f, p) -> *p  [conf=0.95]",
            "csu-02: (k, tʃ, k) -> UNCOMMITTED (dropped under residue_policy='drop')",
            "csu-03: (k, k, k) -> *k  [conf=1.00]",
            "csu-04: (l, l, r) -> *l  [conf=0.90]",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w02", "top1": "*i m u (dropped k)", "lnp": "-1.39", "alt": "RESIDUE PENALTY", "ok": False},
            {"id": "w03", "top1": "*e l a (dropped k)", "lnp": "-1.39", "alt": "RESIDUE PENALTY", "ok": False},
            {"id": "w04", "top1": "*k a p u", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w05", "top1": "*p i i (dropped k)", "lnp": "-2.08", "alt": "RESIDUE PENALTY", "ok": False},
        ],
    },
    "flipped": {
        "label": "3. Flipped Directionality (*tʃ > k)",
        "badge": "AUDITABLE ERROR",
        "badge_tone": "warning",
        "unaccounted_rate": "0.0% (0 / 22 cols)",
        "guard_status": "PASS (consistent rule, wrong diachronic direction)",
        "traceability": "100% Inspectable: fault pinpointed to csu-02 -> *tʃ",
        "summary": (
            "The model commits an unnatural reversal (*tʃ > k in A & C before {i, e}). Because "
            "the assembler enforces Neogrammarian regularity, EVERY matching word systematically "
            "emits *tʃ. Linguists can audit and reject the single faulty rule instead of hunting bugs."
        ),
        "rules": [
            "csp-01: (p, f, p) -> *p  [conf=0.95]",
            "csu-02: (k, tʃ, k) -> *tʃ / _ {i, e}  [conf=0.60, unnatural reversal!]",
            "csu-03: (k, k, k) -> *k  [conf=1.00]",
            "csu-04: (l, l, r) -> *l  [conf=0.90]",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w02", "top1": "*tʃ i m u", "lnp": "0.00", "alt": "Regular error from csu-02", "ok": False},
            {"id": "w03", "top1": "*tʃ e l a", "lnp": "0.00", "alt": "Regular error from csu-02", "ok": False},
            {"id": "w04", "top1": "*k a p u", "lnp": "0.00", "alt": "—", "ok": True},
            {"id": "w05", "top1": "*p i tʃ i", "lnp": "-0.69", "alt": "*m - p i tʃ i (ln p = -0.69)", "ok": False},
        ],
    },
    "naked": {
        "label": "4. Naked LLM (Direct Words, No Harness)",
        "badge": "BLACK-BOX RISK",
        "badge_tone": "error",
        "unaccounted_rate": "Unmeasured (0 rules committed)",
        "guard_status": "BYPASSED (no alignment or residue accounting)",
        "traceability": "Non-Neogrammarian: contradicts itself across w02 vs w03",
        "summary": (
            "When asked to output *proto-forms directly, an unharnessed LLM has no regularity lock: "
            "it guesses *tʃimu on w02 yet *kela on w03 (same conditioning vowel class!), and "
            "copies the single-witness prefix *mpiki without assigning uncertainty."
        ),
        "rules": [
            "No correspondence rules committed (free-text generation only).",
        ],
        "outputs": [
            {"id": "w01", "top1": "*p i k a", "lnp": "n/a", "alt": "—", "ok": True},
            {"id": "w02", "top1": "*tʃ i m u", "lnp": "n/a", "alt": "Contradicts w03 *kela!", "ok": False},
            {"id": "w03", "top1": "*k e l a", "lnp": "n/a", "alt": "Contradicts w02 *tʃimu!", "ok": False},
            {"id": "w04", "top1": "*k a p u", "lnp": "n/a", "alt": "—", "ok": True},
            {"id": "w05", "top1": "*m p i k i", "lnp": "n/a", "alt": "Keeps ungrounded prefix", "ok": False},
        ],
    },
}

# 4D. Bottom-up tree traversal stages (modeled on Polynesian benchmark tree)
_TREE_STAGES: dict[str, dict[str, Any]] = {
    "stage1": {
        "label": "Stage 1: Tips -> Lower Clades (top-k = 3)",
        "active_nodes": ["marquesic", "tahitic"],
        "children": ["Hawaiian", "NorthMarquesan", "Maori", "Tahitian"],
        "outgroups": ["Samoan", "Tongan", "Niuean"],
        "headline": "Leaf taxa feed lower clades; each clade runs in its own clean session.",
        "detail": (
            "At `marquesic` (Hawaiian hoʔo+lono + NorthMarquesan ʔono), the model only observes "
            "its two active children plus optional outgroups via `polarize`. Using `--survey-child-beam-top-k 3`, "
            "it emits a normalized candidate distribution (ln p <= 0) for the parent node instead of a brittle 1-best string."
        ),
        "beam": [
            {"cand": "*l o ŋ o", "prob": "0.68", "lnp": "-0.39"},
            {"cand": "*r o ŋ o", "prob": "0.27", "lnp": "-1.31"},
            {"cand": "*ʔ o n o", "prob": "0.05", "lnp": "-3.00"},
        ],
        "isolation": [
            "Fresh `AgentContext`: 0 chat turns shared with `tahitic` or `tongic`.",
            "Leaf synonyms uncapped; internal child beams capped at rank <= 3.",
            "All `csu-*`, `seg-*`, and `hyp-*` handles stay strictly node-local.",
        ],
    },
    "stage2": {
        "label": "Stage 2: Intermediate Node + Outgroup polarize",
        "active_nodes": ["central_eastern"],
        "children": ["marquesic", "tahitic"],
        "outgroups": ["Samoan", "Tongan", "Niuean"],
        "headline": "`central_eastern` reads child beams (k=3) and queries `polarize` on outgroups.",
        "detail": (
            "`central_eastern` receives ONLY the top-3 beams from `marquesic` and `tahitic` (with "
            "internal `set_id`s stripped from `PriorNodeInventory`). To resolve Hawaiian/Marquesan l/ʔ "
            "against Tahitic r (*r vs *l), it calls `polarize` on external outgroups Samoan and Tongic."
        ),
        "beam": [
            {"cand": "*r o ŋ o", "prob": "0.74", "lnp": "-0.30"},
            {"cand": "*l o ŋ o", "prob": "0.24", "lnp": "-1.43"},
            {"cand": "*ʔ o n o", "prob": "0.02", "lnp": "-3.91"},
        ],
        "isolation": [
            "New session starts from scratch: cannot peek at unvisited root or `marquesic` chat history.",
            "`get_node_reconstruction` exposes `PriorNodeInventory` with `set_id`s explicitly stripped.",
            "`polarize` reports outgroup reflexes without forcing an automatic decision.",
        ],
    },
    "stage3": {
        "label": "Stage 3: Child Beams -> Root (0.50 / 0.50 Cladistic Tie)",
        "active_nodes": ["proto_polynesian"],
        "children": ["tongic", "nuclear_polynesian"],
        "outgroups": [],
        "headline": "At a binary root (d = 2), single-branch affixes become principled 0.50 / 0.50 ties.",
        "detail": (
            "At `proto_polynesian` (binary split between `tongic` and `nuclear_polynesian`), no external "
            "outgroup exists! When an outer affix like `fe+` / `faʔa+` appears as unresolved peripheral "
            "residue on one branch, P3 `cladistic_tie` splits probability mass 0.5000 / 0.5000 (ln p = -0.69), "
            "placing the bare stem `*r o ŋ o` at rank 1 via `STEM_FIRST_TIE_BREAK_EPSILON = 1e-4`."
        ),
        "beam": [
            {"cand": "*r o ŋ o", "prob": "0.5000", "lnp": "-0.69"},
            {"cand": "*f e + r o ŋ o", "prob": "0.5000", "lnp": "-0.69"},
        ],
        "isolation": [
            "Combines `tongic` & `nuclear_polynesian` beams via LogSumExp normalization.",
            "Normalized beam scores strictly obey ln(p) <= 0 (0 / 1,803 positive scores in B10b).",
            "No outgroups left at root: P3 avoids arbitrary Unicode tie-breaking.",
        ],
    },
}

# 5. B10b Leakage Exhibits & Confidence Calibration Data
_B10B_EXHIBITS: dict[str, dict[str, str]] = {
    "ppn_longo": {
        "pill": "PPn *loŋo Leak",
        "scope": "Polynesian · marquesic · Concept 1408 HEAR",
        "defect_tag": "Memorized Proto-Form (Contradicts Dataset Gold *roŋo!)",
        "quote": (
            "\"Hawaiian ho'o+ is a causative prefix; the root lono aligns with "
            "North Marquesan 'ono (PPn *loŋo).\""
        ),
        "explanation": (
            "In `realign` and `commit_reconstruction`, `gemini-3.8-flash` cited textbook `PPn *loŋo` "
            "and Hawaiian causative morphology `ho'o-` (`*faka-loŋo`). Ironically, the benchmark's "
            "verified dataset target is `*roŋo` (`['r', 'o', 'ŋ', 'o']`)—proving the model recited "
            "standard literature from memory rather than deriving the form strictly from input columns."
        ),
    },
    "ethnonyms": {
        "pill": "Alternate Ethnonyms",
        "scope": "Burmish · maruic · Node Summary",
        "defect_tag": "Unprovided Glottonym Lookup (34.6% Leakage Family)",
        "quote": (
            "\"Reconstruction of Proto-Maruic from its four active direct daughters: "
            "Atsi (Zaiwa), Bola, Lashi (Leqi), and Maru (Langsu).\""
        ),
        "explanation": (
            "The input JSON contains only `Atsi`, `Bola`, `Lashi`, and `Maru`. The parenthetical "
            "alternate ethnonyms `Zaiwa`, `Leqi`, and `Langsu`—along with textbook labels like "
            "`Proto-Burmish tone 1` / `Tone 2`—were pulled straight from pretraining weights. Across "
            "Burmish, 47 of 136 committed shared claims (34.6%) contained explicit external leakage."
        ),
    },
    "contact": {
        "pill": "Contact & Borrowing",
        "scope": "Polynesian · futunic · lima & *s Claims",
        "defect_tag": "External Borrowing History Absent from Input",
        "quote": (
            "\"Proto-Polynesian *lima 'five' is retained in East Futuna ... East Uvea "
            "borrowed nima from Tongan.\" / \"*s > h (reinforced by Tongan contact).\""
        ),
        "explanation": (
            "The model cited Tongan contact reinforcement and specific East Uvea borrowing events that "
            "appear nowhere in the input wordlist. Worse, at `nuclear_polynesian` it triggered 7 "
            "`unanimous_outgroup_contradiction` hard defects—overriding unanimous Tongic `h` reflexes "
            "to assert textbook `*s`."
        ),
    },
    "marquesic_defects": {
        "pill": "4 Marquesic Hard Defects",
        "scope": "Polynesian · marquesic · Concepts 763, 1203, 628, 1217",
        "defect_tag": "4 uninspected_outgroup_citation Hard Defects",
        "quote": (
            "\"Outgroups show *l in Western Polynesian (Futunic, Tongic, Samoan) and *r in "
            "Tahitic (Maori, Rarotongan, Tahitian)...\" [while concept_outgroup_forms_seen == False]"
        ),
        "explanation": (
            "During the `marquesic` session, the model never queried outgroup forms for concepts 763 "
            "(SKIN), 1203 (LONG), 628 (LEAF), or 1217 (FATHER). Yet its committed rationales cited "
            "specific Maori, Rarotongan, Tahitian, Samoan, and `PPn *matua` forms from memory. On "
            "blind synthetic trees, fabricating uninspected outgroups breaks provenance completely."
        ),
    },
}

_CONFIDENCE_COMPARISON: dict[str, dict[str, Any]] = {
    "b10b_vs_r04": {
        "label": "B10b Real (N=1,640) vs. Blind R04 (gemini-3.8-flash, N=57)",
        "caption": (
            "Real families (`B10b`: Burmish + Polynesian, N = 1,640 commitments) vs. anonymized "
            "synthetic Stage C tree (`R04`, N = 57 commitments), both run on `gemini-3.8-flash`. "
            "On familiar families, 0.0% of commitments drop below 0.90; on blind trees, true "
            "unresolved ties separate cleanly at 0.50 (4/57 = 7.0%)."
        ),
        "series_b_name": "Blind Synthetic R04 (gemini-3.8-flash, N=57)",
        "bins": [
            {"bin": "0.50", "real_pct": 0.0, "real_n": "0", "synth_pct": 7.0, "synth_n": "4"},
            {"bin": "0.65–0.70", "real_pct": 0.0, "real_n": "0", "synth_pct": 0.0, "synth_n": "0*"},
            {"bin": "0.85–0.90", "real_pct": 4.6, "real_n": "76", "synth_pct": 33.3, "synth_n": "19"},
            {"bin": "0.95", "real_pct": 28.8, "real_n": "473", "synth_pct": 0.0, "synth_n": "0"},
            {"bin": "1.00", "real_pct": 66.5, "real_n": "1,091", "synth_pct": 59.6, "synth_n": "34"},
        ],
        "footnote": "*In R03 Stage A (`gemini-3.8-flash`, N=10 claims), 70.0% (7/10) landed at 0.70 and 30.0% (3/10) at 0.90.",
    },
    "b10b_vs_r04b": {
        "label": "B10b Real (N=1,640) vs. Blind R04b (qwen3.8-27b, N=57)",
        "caption": (
            "Comparing `B10b` real-family overconfidence (N = 1,640) against an open-weight model "
            "(`qwen3.8-27b-splash`) on anonymized `R04b` (N = 57). Without memorized family names, "
            "confidence grades smoothly across outgroup strength: 0.50 (ties), 0.65–0.70 (weak), "
            "0.85–0.90 (3-of-3 outgroups & unanimous sets)."
        ),
        "series_b_name": "Blind Synthetic R04b (qwen3.8-27b, N=57)",
        "bins": [
            {"bin": "0.50", "real_pct": 0.0, "real_n": "0", "synth_pct": 7.0, "synth_n": "4"},
            {"bin": "0.65–0.70", "real_pct": 0.0, "real_n": "0", "synth_pct": 29.8, "synth_n": "17"},
            {"bin": "0.85–0.90", "real_pct": 4.6, "real_n": "76", "synth_pct": 63.2, "synth_n": "36"},
            {"bin": "0.95", "real_pct": 28.8, "real_n": "473", "synth_pct": 0.0, "synth_n": "0"},
            {"bin": "1.00", "real_pct": 66.5, "real_n": "1,091", "synth_pct": 0.0, "synth_n": "0"},
        ],
        "footnote": "R04b exact counts (N=57): 4 at 0.50, 11 at 0.65, 6 at 0.70, 2 at 0.85, 34 at 0.90, 0 at 1.00.",
    },
}


# ---------------------------------------------------------------------------
# HTML Builders
# ---------------------------------------------------------------------------


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _render_ch1_table() -> str:
    daughters = ("Tongan", "Samoan", "Maori", "Hawaiian")
    header_cells = (
        '<th scope="col" class="wt1-th-sticky">Concept</th>'
        + "".join(f'<th scope="col">{_esc(d)}</th>' for d in daughters)
        + '<th scope="col" id="wt1-ch1-proto-col">Inferred *Proto-Form</th>'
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
                        f'aria-pressed="false" title="Inspect correspondence for {_esc(tok)}">'
                        f"{_esc(tok)}</button>"
                    )
                else:
                    seg_html.append(f'<span class="wt1-seg-vowel">{_esc(tok)}</span>')
            cells.append(f'<td><div class="wt1-seg-row">{"".join(seg_html)}</div></td>')

        # Initial proto cell defaults to "majority" mode so user immediately feels the trap
        verdict = row["majority_verdict"]
        verdict_cls = (
            "wt1-proto-ok"
            if verdict == "ok_coincidental"
            else ("wt1-proto-tie" if verdict == "tie" else "wt1-proto-bad")
        )
        cells.append(
            f'<td class="wt1-proto-cell" data-wt1-concept="{_esc(row["concept_id"])}">'
            f'<span class="wt1-proto-chip {verdict_cls}">{_esc(row["majority_guess"])}</span>'
            f'<span class="wt1-proto-note">{_esc(row["majority_note"])}</span>'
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
    <div class="wt1-card space-y-4">
      <div class="wt1-card-head">
        <div>
          <h3 class="wt1-card-title">Interactive Micro-Sandbox 1: String Majority Vote vs. Comparative Correspondences</h3>
          <p class="wt1-card-sub">
            Five real Polynesian cognate sets (<span class="font-mono">benchmarks/polynesian.json</span>,
            <em>Lexibank</em>). Switch estimation modes or tap any consonant or correspondence pill.
          </p>
        </div>
        <div class="wt1-seg-toggle" role="group" aria-label="Reconstruction mode">
          <button type="button" class="wt1-toggle-btn" data-wt1-ch1-mode="majority" aria-pressed="true">
            Naive String Majority
          </button>
          <button type="button" class="wt1-toggle-btn" data-wt1-ch1-mode="comparative" aria-pressed="false">
            Comparative Correspondence System
          </button>
        </div>
      </div>

      <div class="wt1-table-wrap" tabindex="0" role="region" aria-label="Five-word Polynesian alignment table">
        <table class="wt1-table" id="wt1-ch1-table">
          <thead><tr>{header_cells}</tr></thead>
          <tbody>{"".join(body_rows)}</tbody>
        </table>
      </div>

      <div class="space-y-2">
        <div class="wt1-micro-label">Select a recurrent correspondence column to trace across the table:</div>
        <div class="wt1-pill-strip" role="group" aria-label="Correspondence classes">
          {"".join(corr_pills)}
        </div>
      </div>

      <div id="wt1-ch1-inspector" class="wt1-callout" aria-live="polite">
        <div class="wt1-callout-head">
          <span class="wt1-badge wt1-badge-primary font-mono" id="wt1-ch1-corr-vec">{_esc(init_corr["vector"])} &#8594; {_esc(init_corr["proto"])}</span>
          <strong class="text-sm" id="wt1-ch1-corr-label">{_esc(init_corr["label"])}</strong>
        </div>
        <p class="text-sm wt1-muted" id="wt1-ch1-corr-body">{_esc(init_corr["majority_trap"])} {_esc(init_corr["comparative_logic"])}</p>
      </div>

      <p class="wt1-wink">
        <em>Side note:</em> If you already recognized these five Polynesian words from memory, hold onto that exact feeling—we will put it under a microscope in Chapter 5.
      </p>
    </div>
    """


def _render_ch1() -> str:
    return f"""
    <article id="wt1-ch1" data-wt-chapter="wt1-ch1" class="wt-chapter wt1-chapter space-y-5">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 01</span>
        <h2 class="wt1-ch-title">The Comparative Method: Why Regularity Beats Surface Similarity</h2>
      </header>

      <div class="wt1-prose space-y-3">
        <p>
          Historical linguistics already possesses one of science's sharpest discrete inference engines.
          Without observing a single audio recording of an ancestral speech community, the comparative
          method reconstructs unwritten proto-languages from one structural asymmetry:
          <strong>sound change is regular across the lexicon</strong>.
        </p>
        <p>
          Suppose three out of four Polynesian daughters share <span class="font-mono">h</span> in the
          word for <em>NOSE</em> (<span class="font-mono">i h u</span> vs. Samoan <span class="font-mono">i s u</span>).
          If you average strings slot-by-slot or take a majority vote, the three innovating daughters
          outvote the single conservative witness and reconstruct <span class="font-mono">*i h u</span>—which
          is backwards. Instead, a comparative linguist tracks <strong>positional correspondence vectors</strong>
          across every word, separating shared innovations from retentions and distinguishing
          <span class="font-mono">(h, s, h, h) &#8594; *s</span> from <span class="font-mono">(f, f, h, h) &#8594; *f</span>.
        </p>
      </div>

      {_render_ch1_table()}

      <details class="wt1-details">
        <summary class="wt1-details-summary">Under the Hood: Correspondence Vectors vs. Surface Majority</summary>
        <div class="wt1-details-body space-y-2">
          <p>
            Mathematically, naive consensus operates independently on one row at a time:
            <span class="font-mono">argmax_c count(x_i = c)</span> treats each word as an isolated urn.
            By contrast, partitioning the lexicon by <strong>alignment column tuple</strong>
            <span class="font-mono">(x_Tongan, x_Samoan, x_Maori, x_Hawaiian)</span> preserves joint covariation:
          </p>
          <ul class="wt1-list">
            <li><strong>Split detection:</strong> Maori shows <span class="font-mono">f</span> in <em>HOUSE</em> (<span class="font-mono">fare</span>) and <span class="font-mono">h</span> in <em>FIRE</em> (<span class="font-mono">ahi</span>), creating two tuples <span class="font-mono">(f,f,f,h)</span> and <span class="font-mono">(f,f,h,h)</span> that collapse back into one proto-phoneme <span class="font-mono">*f</span> once vowel context <span class="font-mono">_ &#123;i, o, u&#125;</span> is checked.</li>
            <li><strong>Merger disambiguation:</strong> Both <em>FIRE</em> and <em>NOSE</em> end up as <span class="font-mono">h</span> in Maori and Hawaiian, yet their column tuples <span class="font-mono">(f,f,h,h)</span> vs. <span class="font-mono">(h,s,h,h)</span> never collide.</li>
            <li><strong>Asymmetric directionality:</strong> Debuccalizations (<span class="font-mono">*k &gt; ʔ</span>, <span class="font-mono">*s &gt; h</span>) recur cross-linguistically far more often than unconditioned fortitions (<span class="font-mono">*ʔ &gt; k</span>, <span class="font-mono">*h &gt; s</span>), breaking 2-vs-2 ties like <em>LOUSE</em> (<span class="font-mono">*kutu</span>).</li>
          </ul>
        </div>
      </details>
    </article>
    """


def _render_ch2() -> str:
    svg_schematic = """
    <div class="wt1-figure wt1-reveal">
      <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Diagram of coupled phonological ambiguities">
        <svg viewBox="0 0 580 198" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch2-svg-title">
          <title id="wt1-ch2-svg-title">Many-to-one mergers and context erosion make sound-law inversion a joint search</title>
          <defs>
            <marker id="wt1-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-muted" />
            </marker>
            <marker id="wt1-arr-primary" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-primary" />
            </marker>
          </defs>

          <!-- Column Headers -->
          <text x="86" y="22" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-muted">Proto-States (Latent)</text>
          <text x="290" y="22" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-muted">Coupled Mechanisms</text>
          <text x="494" y="22" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-muted">Daughter Reflexes</text>

          <!-- Left Proto Nodes -->
          <rect x="14" y="42" width="144" height="36" rx="6" class="wt1-svg-box-latent" />
          <text x="86" y="65" text-anchor="middle" font-size="14" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*f</text>

          <rect x="14" y="96" width="144" height="36" rx="6" class="wt1-svg-box-latent" />
          <text x="86" y="119" text-anchor="middle" font-size="14" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*s</text>

          <rect x="14" y="150" width="144" height="36" rx="6" class="wt1-svg-box-latent" />
          <text x="86" y="173" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg wt1-svg-mono">*k, *t + affix</text>

          <!-- Middle Mechanism Pills -->
          <rect x="212" y="42" width="156" height="36" rx="6" class="wt1-svg-box-muted" />
          <text x="290" y="65" text-anchor="middle" font-size="12" class="wt1-svg-fg">Split: _ &#123;i, o, u&#125;</text>

          <rect x="212" y="96" width="156" height="36" rx="6" class="wt1-svg-box-focus" />
          <text x="290" y="119" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-primary">Merger into /h/</text>

          <rect x="212" y="150" width="156" height="36" rx="6" class="wt1-svg-box-muted" />
          <text x="290" y="173" text-anchor="middle" font-size="12" class="wt1-svg-fg">Chain shift + seam</text>

          <!-- Right Observed Nodes -->
          <rect x="422" y="42" width="144" height="36" rx="6" class="wt1-svg-box-obs" />
          <text x="494" y="65" text-anchor="middle" font-size="13" font-weight="600" class="wt1-svg-fg wt1-svg-mono">f / h</text>

          <rect x="422" y="96" width="144" height="36" rx="6" class="wt1-svg-box-obs-focus" />
          <text x="494" y="119" text-anchor="middle" font-size="14" font-weight="700" class="wt1-svg-primary wt1-svg-mono">h (merged)</text>

          <rect x="422" y="150" width="144" height="36" rx="6" class="wt1-svg-box-obs" />
          <text x="494" y="173" text-anchor="middle" font-size="12" font-weight="600" class="wt1-svg-fg wt1-svg-mono">ʔ / k / faʔa+</text>

          <!-- Paths -->
          <line x1="160" y1="60" x2="208" y2="60" class="wt1-svg-line-muted" marker-end="url(#wt1-arr-muted)" />
          <line x1="370" y1="60" x2="418" y2="60" class="wt1-svg-line-muted" marker-end="url(#wt1-arr-muted)" />

          <line x1="160" y1="68" x2="208" y2="106" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-primary)" />
          <line x1="160" y1="114" x2="208" y2="114" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-primary)" />
          <line x1="370" y1="114" x2="418" y2="114" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-primary)" />

          <line x1="160" y1="168" x2="208" y2="168" class="wt1-svg-line-muted" marker-end="url(#wt1-arr-muted)" />
          <line x1="370" y1="168" x2="418" y2="168" class="wt1-svg-line-muted" marker-end="url(#wt1-arr-muted)" />
        </svg>
      </div>
      <figcaption class="wt1-figcaption">
        <strong>Figure 2.1 — One reflex, multiple histories.</strong> Dashed boxes mark latent proto-phonemes; solid blue arrows trace non-invertible merger ambiguity where <span class="font-mono">*f</span> and <span class="font-mono">*s</span> collapse into <span class="font-mono">/h/</span>.
      </figcaption>
    </div>
    """

    return f"""
    <article id="wt1-ch2" data-wt-chapter="wt1-ch2" class="wt-chapter wt1-chapter space-y-5">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 02</span>
        <h2 class="wt1-ch-title">Why Automating It Is Hard (And What Supervised Neural Models Achieved)</h2>
      </header>

      <div class="wt1-prose space-y-3">
        <p>
          If the comparative method works so cleanly by hand, why has automating it remained hard for
          decades? Because a working linguist rarely solves alignment, morphology, and sound laws one at
          a time. Instead, all five pieces are coupled inside a single joint inference problem:
        </p>
        <ul class="wt1-list">
          <li><strong>Multi-way phonetic alignment:</strong> Inserting deletion gaps across <em>K</em> daughters simultaneously without misaligning epenthetic vowels.</li>
          <li><strong>Conditioned splits &amp; counterbled triggers:</strong> Recognizing <span class="font-mono">*k &gt; tʃ / _ &#123;i, e&#125;</span> even when a later sound change (<span class="font-mono">*i &gt; e / _ #</span> or vowel loss) blurs or hides the original trigger.</li>
          <li><strong>Morpheme seams (<span class="font-mono">+</span> / <span class="font-mono">-</span>):</strong> Separating uneven prefixes (<span class="font-mono">faʔa+</span>, <span class="font-mono">hoʔo+</span>) and compounds so affixes do not shift stem columns out of register.</li>
          <li><strong>Chain shifts:</strong> Hawaiian <span class="font-mono">*k &gt; ʔ</span> followed by <span class="font-mono">*t &gt; k</span> breaks naive surface matching because daughter <span class="font-mono">k</span> reflects two different ancestors depending on position.</li>
          <li><strong>Lexical turnover &amp; cryptic loans:</strong> Separating genuine vertical cognates from horizontal borrowings (such as East Uvea borrowing <span class="font-mono">nima</span> from Tongan).</li>
        </ul>
      </div>

      {svg_schematic}

      <div class="wt1-grid-2">
        <div class="wt1-card wt1-card-soft space-y-2">
          <div class="wt1-badge wt1-badge-success">What Supervised Neural Models Achieved</div>
          <h3 class="wt1-card-title">Strong Function Approximators When Labels Exist</h3>
          <p class="text-sm wt1-muted">
            Sequence-to-sequence RNNs and Transformers changed the landscape on benchmarked families.
            Given hundreds of attested <span class="font-mono">(daughter_1, ..., daughter_K) -&gt; *proto</span>
            training pairs from the <em>same</em> family, cross-entropy training directly fits the conditional
            mapping, achieving low normalized edit distance and strong exact-form accuracy on held-out cognate sets.
          </p>
        </div>
        <div class="wt1-card wt1-card-soft space-y-2">
          <div class="wt1-badge wt1-badge-warning">Where They Hit a Wall</div>
          <h3 class="wt1-card-title">Implicit Mapping, Zero Family-Specific Generalization</h3>
          <p class="text-sm wt1-muted">
            A supervised Transformer learns an opaque statistical mapping tuned to the sound laws of its
            training family. It does not emit explicit, inspectable sound laws, and—crucially—it still
            depends on human linguists having already reconstructed the training set.
          </p>
        </div>
      </div>

      <details class="wt1-details">
        <summary class="wt1-details-summary">Under the Hood: Why Joint Combinatorial Search Explodes</summary>
        <div class="wt1-details-body space-y-2">
          <p>
            Consider aligning just <span class="font-mono">K = 10</span> daughters over words of length
            <span class="font-mono">L = 6</span>, choosing morpheme split points, and partitioning
            each column into conditioned vs. unconditioned correspondence sets. Even before testing
            rule orderings (feeding vs. counterbleeding cascades), the number of valid multi-way
            gap placements and candidate splits grows super-exponentially with <span class="font-mono">K</span>.
          </p>
          <p>
            Supervised neural models sidestep this combinatorial explosion by memorizing the target family's
            reflex-to-proto map directly from gold pairs—which brings us straight to the catch.
          </p>
        </div>
      </details>
    </article>
    """


def _render_ch3() -> str:
    return """
    <article id="wt1-ch3" data-wt-chapter="wt1-ch3" class="wt-chapter wt1-chapter space-y-5">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 03</span>
        <h2 class="wt1-ch-title">The Supervised Catch-22: Accurate Where We Don't Need It</h2>
      </header>

      <div class="wt1-prose space-y-3">
        <p>
          For a historical linguist evaluating a new method, there is a sobering irony behind
          within-family supervised accuracy: <strong>the models work best precisely on language families
          where the reconstruction work is already finished</strong>.
        </p>
        <p>
          Splitting a published database like <em>Proto-Polynesian</em> or <em>Proto-Romance</em> into
          80% training words and 20% test words assumes someone already reconstructed hundreds of
          gold proto-forms and worked out the family's sound laws. In real field discovery on an
          undescribed family, you get <strong>zero</strong> gold proto-forms—only tip wordlists and
          a phylogeny. And training on Family A to zero-shot Family B fails because sound laws are
          contingent historical events, not a universal phonetic decoder.
        </p>
      </div>

      <div class="wt1-card space-y-4">
        <div class="wt1-card-head">
          <div>
            <h3 class="wt1-card-title">Interactive Comparison: Supervised Interpolation vs. The Unsupervised Frontier</h3>
            <p class="wt1-card-sub" id="wt1-ch3-sub">
              Toggle between the benchmark split (80% labeled internal proto-forms) and true blind discovery (0% gold labels).
            </p>
          </div>
          <div class="wt1-seg-toggle" role="group" aria-label="Supervision regime toggle">
            <button type="button" class="wt1-toggle-btn" data-wt1-ch3-mode="supervised" aria-pressed="true">
              Within-Family Supervised (80% Gold)
            </button>
            <button type="button" class="wt1-toggle-btn" data-wt1-ch3-mode="unsupervised" aria-pressed="false">
              True Unsupervised Frontier (0 Gold)
            </button>
          </div>
        </div>

        <div class="wt1-grid-asym">
          <div class="wt1-figure wt1-figure-compact">
            <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Phylogenetic supervision state diagram">
              <svg id="wt1-ch3-tree-svg" viewBox="0 0 460 212" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch3-svg-title">
                <title id="wt1-ch3-svg-title">Same phylogenetic tree under supervised 80% gold vs unsupervised 0% gold</title>
                <!-- Edges (same geometry in both modes) -->
                <path d="M 76 115 H 140 V 62 H 210" class="wt1-svg-branch" />
                <path d="M 140 115 V 172 H 352" class="wt1-svg-branch" />
                <path d="M 210 62 V 36 H 352" class="wt1-svg-branch" />
                <path d="M 210 62 V 88 H 276" class="wt1-svg-branch" />
                <path d="M 276 88 V 72 H 352" class="wt1-svg-branch" />
                <path d="M 276 88 V 114 H 352" class="wt1-svg-branch" />
                <path d="M 140 172 V 150 H 352" class="wt1-svg-branch" />
                <path d="M 140 172 V 192 H 352" class="wt1-svg-branch" />

                <!-- Observed Leaf Tips -->
                <circle cx="352" cy="36" r="5.5" class="wt1-svg-dot-obs" />
                <text x="364" y="40" font-size="12" class="wt1-svg-fg">Maori</text>

                <circle cx="352" cy="72" r="5.5" class="wt1-svg-dot-obs" />
                <text x="364" y="76" font-size="12" class="wt1-svg-fg">Hawaiian</text>

                <circle cx="352" cy="114" r="5.5" class="wt1-svg-dot-obs" />
                <text x="364" y="118" font-size="12" class="wt1-svg-fg">N. Marquesan</text>

                <circle cx="352" cy="150" r="5.5" class="wt1-svg-dot-obs" />
                <text x="364" y="154" font-size="12" class="wt1-svg-fg">Samoan</text>

                <circle cx="352" cy="192" r="5.5" class="wt1-svg-dot-obs" />
                <text x="364" y="196" font-size="12" class="wt1-svg-fg">Tongan</text>

                <!-- Internal Nodes (State toggles via JS classes/text) -->
                <circle id="wt1-ch3-n-marq" cx="276" cy="88" r="7" class="wt1-svg-dot-known" />
                <text x="270" y="106" text-anchor="end" font-size="12" class="wt1-svg-muted">Marquesic</text>

                <circle id="wt1-ch3-n-nuc" cx="210" cy="62" r="7" class="wt1-svg-dot-known" />
                <text x="204" y="50" text-anchor="end" font-size="12" class="wt1-svg-muted">Nuclear Pn</text>

                <circle id="wt1-ch3-n-tong" cx="140" cy="172" r="7" class="wt1-svg-dot-known" />
                <text x="134" y="192" text-anchor="end" font-size="12" class="wt1-svg-muted">Tongic</text>

                <circle id="wt1-ch3-n-root" cx="76" cy="115" r="8.5" class="wt1-svg-dot-known" />
                <text x="76" y="96" text-anchor="middle" font-size="12" font-weight="700" id="wt1-ch3-root-lbl" class="wt1-svg-primary">Root *PPn (80% gold)</text>
              </svg>
            </div>
            <figcaption class="wt1-figcaption">
              <strong>Figure 3.1 — Observed vs. latent nodes.</strong> Filled circles denote observed or gold-labeled varieties; open circles denote unobserved ancestral proto-languages.
            </figcaption>
          </div>

          <div class="space-y-3">
            <div id="wt1-ch3-status" class="wt1-callout" aria-live="polite">
              <div class="wt1-callout-head">
                <span class="wt1-badge wt1-badge-warning" id="wt1-ch3-badge">CIRCULAR FOR DISCOVERY</span>
                <strong class="text-sm" id="wt1-ch3-head">80% Gold Proto-Forms Already Solved by Humans</strong>
              </div>
              <p class="text-sm wt1-muted" id="wt1-ch3-desc">
                The model sees hundreds of solved ancestral forms (<span class="font-mono">*fale, *afi, *isu, *kutu...</span>)
                and fits the remaining 20% test concepts. If no human linguist has solved the family yet, this setup cannot run.
              </p>
            </div>

            <div class="wt1-mini-panel space-y-2">
              <div class="wt1-micro-label">Why Cross-Family Zero-Shot Fails: Same Surface <span class="font-mono">/h/</span>, Four Different Histories</div>
              <div class="wt1-table-wrap" tabindex="0" role="region" aria-label="Cross-family origin of phoneme h">
                <table class="wt1-table wt1-table-compact">
                  <thead>
                    <tr>
                      <th scope="col">Family</th>
                      <th scope="col">Law</th>
                      <th scope="col">Example Reflex</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <th scope="row">Hawaiian (Polynesian)</th>
                      <td class="font-mono">*f, *s &gt; h</td>
                      <td class="font-mono">hale &lt; *fale · ihu &lt; *isu</td>
                    </tr>
                    <tr>
                      <th scope="row">Japanese (Japonic)</th>
                      <td class="font-mono">*p &gt; ɸ &gt; h</td>
                      <td class="font-mono">ha &lt; *pa (leaf/tooth)</td>
                    </tr>
                    <tr>
                      <th scope="row">Germanic (First Shift)</th>
                      <td class="font-mono">*k &gt; x &gt; h</td>
                      <td class="font-mono">horn &lt; *krnom</td>
                    </tr>
                    <tr>
                      <th scope="row">Ancient Greek</th>
                      <td class="font-mono">*s &gt; h / #_V</td>
                      <td class="font-mono">hepta &lt; *septm</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </div>

      <details class="wt1-details">
        <summary class="wt1-details-summary">Under the Hood: Discriminative Prediction vs. Blind Structural Inversion</summary>
        <div class="wt1-details-body space-y-2">
          <p>
            A supervised neural model fits a conditional distribution <span class="font-mono">P_theta(y* | x_1..K)</span>
            by minimizing cross-entropy over labeled pairs <span class="font-mono">(x^(i), y*^(i))</span>.
            That requires <span class="font-mono">y*</span> at training time—and implicitly hard-codes the training family's
            sound-change mapping into <span class="font-mono">theta</span>.
          </p>
          <p>
            True unsupervised comparative reconstruction receives only <span class="font-mono">(x_1..K, Tree)</span>
            with <strong>zero</strong> <span class="font-mono">y*</span> labels. To solve it without labeled training pairs,
            we need both a cross-linguistic prior over <em>plausible</em> sound changes and a deterministic engine
            that enforces lexical regularity across every word.
          </p>
        </div>
      </details>
    </article>
    """


def _render_ch4() -> str:
    # 4B Tool Pills
    tool_pills = []
    for idx, (tid, info) in enumerate(_HARNESS_TOOLS.items()):
        pressed = "true" if idx == 0 else "false"
        tool_pills.append(
            f'<button type="button" class="wt1-pill-btn" data-wt1-tool="{_esc(tid)}" '
            f'aria-pressed="{pressed}"><span class="font-mono">{_esc(info["title"])}</span></button>'
        )
    init_tool = _HARNESS_TOOLS["summarize_correspondences"]

    # 4C Mode Buttons & Initial Mode
    mode_btns = []
    for idx, (mid, minfo) in enumerate(_ASSEMBLY_MODES.items()):
        pressed = "true" if idx == 0 else "false"
        mode_btns.append(
            f'<button type="button" class="wt1-toggle-btn" data-wt1-asm-mode="{_esc(mid)}" '
            f'aria-pressed="{pressed}">{_esc(minfo["label"])}</button>'
        )
    init_mode = _ASSEMBLY_MODES["conditioned"]

    init_rules_html = "".join(f"<li>{_esc(r)}</li>" for r in init_mode["rules"])
    init_word_rows = []
    for w, out in zip(_ASSEMBLY_WORDS, init_mode["outputs"]):
        st_cls = "wt1-proto-ok" if out["ok"] else "wt1-proto-bad"
        init_word_rows.append(
            f"<tr>"
            f'<th scope="row"><span class="wt1-gloss">{_esc(w["gloss"])}</span> <span class="wt1-cid">{_esc(w["id"])}</span></th>'
            f'<td class="font-mono">{_esc(w["lang_a"])}</td>'
            f'<td class="font-mono">{_esc(w["lang_b"])}</td>'
            f'<td class="font-mono">{_esc(w["lang_c"])}</td>'
            f'<td><span class="wt1-proto-chip {st_cls}">{_esc(out["top1"])}</span></td>'
            f'<td class="font-mono">{_esc(out["lnp"])}</td>'
            f'<td class="text-xs wt1-muted">{_esc(out["alt"])}</td>'
            f"</tr>"
        )

    # 4D Tree Stage Buttons & Initial Stage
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
        f'<span class="font-mono font-bold">{_esc(b["cand"])}</span>'
        f'<span class="font-mono text-xs wt1-muted">P = {_esc(b["prob"])} · ln(p) = {_esc(b["lnp"])}</span>'
        f"</div>"
        for b in init_stage["beam"]
    )
    init_iso_html = "".join(f"<li>{_esc(line)}</li>" for line in init_stage["isolation"])

    return f"""
    <article id="wt1-ch4" data-wt-chapter="wt1-ch4" class="wt-chapter wt1-chapter space-y-6">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 04</span>
        <h2 class="wt1-ch-title">The Unsupervised LLM + Deterministic Harness</h2>
      </header>

      <!-- 4A -->
      <section class="wt1-subcard space-y-3" aria-labelledby="wt1-ch4a-title">
        <div class="wt1-sub-kicker">4A · Informative Diachronic Prior</div>
        <h3 id="wt1-ch4a-title" class="wt1-card-title">Parametric Knowledge Without Target Family Labels</h3>
        <p class="wt1-prose-p">
          In Bayesian inference, when data cannot uniquely identify directionality (as in a 2-vs-2 split
          or a sister merger), you rely on an <strong>informative prior</strong>. Because a pretrained LLM
          has read thousands of phonological descriptions across unrelated languages, its weights encode
          cross-linguistic asymmetries that mimic a typologist's intuition:
        </p>
        <div class="wt1-grid-2">
          <div class="wt1-mini-panel space-y-1">
            <div class="wt1-badge wt1-badge-success">Typologically Natural (High Prior)</div>
            <p class="text-sm wt1-muted">
              Lenition chains (<span class="font-mono">*p &gt; f &gt; h &gt; Ø</span>, <span class="font-mono">*k &gt; ʔ</span>),
              palatalization before front vowels (<span class="font-mono">*k &gt; tʃ / _ &#123;i, e&#125;</span>),
              coda stop glottalization (<span class="font-mono">-p, -t, -k &gt; -ʔ</span>), and nasal place assimilation.
            </p>
          </div>
          <div class="wt1-mini-panel space-y-1">
            <div class="wt1-badge wt1-badge-error">Unnatural Reversals (Low Prior)</div>
            <p class="text-sm wt1-muted">
              Unconditioned fortition (<span class="font-mono">ʔ &gt; k</span>, <span class="font-mono">h &gt; s</span>)
              or spontaneous palatal backing (<span class="font-mono">tʃ &gt; k / _ &#123;i, e&#125;</span>) without
              supporting outgroup witnesses.
            </p>
          </div>
        </div>
        <p class="text-sm wt1-muted">
          Crucially, this typological prior never acts unchecked: we do <strong>not</strong> trust the LLM
          to generate proto-words directly. Instead, we place it inside a deterministic workbench.
        </p>
      </section>

      <!-- 4B -->
      <section class="wt1-subcard space-y-4" aria-labelledby="wt1-ch4b-title">
        <div class="wt1-sub-kicker">4B · Demystifying the Architecture</div>
        <h3 id="wt1-ch4b-title" class="wt1-card-title">What Is a "Harness"? (Interactive Workbench Loop Explorer)</h3>
        <p class="wt1-prose-p">
          A <strong>harness</strong> is simply the deterministic software laboratory wrapped around the LLM.
          Instead of emitting prose answers, the LLM invokes explicit statistical and linguistic tools—like a
          researcher querying alignments, running Fisher exact tests, checking outgroups, and compiling a
          trial lexicon before signing off.
        </p>

        <div class="wt1-figure wt1-figure-compact">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="LLM and deterministic harness feedback loop">
            <svg viewBox="0 0 540 144" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch4b-svg-title">
              <title id="wt1-ch4b-svg-title">Iterative loop between LLM hypothesis proposals and deterministic harness checks</title>
              <defs>
                <marker id="wt1-arr-loop" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-primary" />
                </marker>
                <marker id="wt1-arr-loop-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 9 5 L 0 9 z" class="wt1-svg-arrow-muted" />
                </marker>
              </defs>
              <rect x="20" y="34" width="208" height="82" rx="8" class="wt1-svg-box-obs-focus" />
              <text x="124" y="64" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-primary">LLM Linguist Agent</text>
              <text x="124" y="84" text-anchor="middle" font-size="12" class="wt1-svg-fg">Proposes correspondences,</text>
              <text x="124" y="100" text-anchor="middle" font-size="12" class="wt1-svg-fg">P2-Slim rules &amp; rationales</text>

              <rect x="308" y="34" width="212" height="82" rx="8" class="wt1-svg-box-muted" />
              <text x="414" y="64" text-anchor="middle" font-size="13" font-weight="700" class="wt1-svg-fg">Deterministic Harness</text>
              <text x="414" y="84" text-anchor="middle" font-size="12" class="wt1-svg-muted">Fisher p-screens, aligns,</text>
              <text x="414" y="100" text-anchor="middle" font-size="12" class="wt1-svg-muted">compiles &amp; enforces &gt;5% guard</text>

              <path d="M 232 56 Q 270 36 304 56" fill="none" class="wt1-svg-line-primary" marker-end="url(#wt1-arr-loop)" />
              <text x="268" y="36" text-anchor="middle" font-size="12" font-weight="600" class="wt1-svg-primary">Hypotheses</text>

              <path d="M 304 94 Q 270 116 232 94" fill="none" class="wt1-svg-line-muted" marker-end="url(#wt1-arr-loop-ok)" />
              <text x="268" y="132" text-anchor="middle" font-size="12" class="wt1-svg-muted">p-values, hyp-* &amp; errors</text>
            </svg>
          </div>
          <figcaption class="wt1-figcaption">
            <strong>Figure 4.1 — Hypothesis-and-verification workbench loop.</strong> All alignments, exact Fisher tests, beam probabilities, and residue guards run deterministically in Python.
          </figcaption>
        </div>

        <div class="space-y-2">
          <div class="wt1-micro-label">Inspect the 5 Core Workbench Tools (click any tool):</div>
          <div class="wt1-pill-strip" role="group" aria-label="Harness tools">
            {"".join(tool_pills)}
          </div>
        </div>

        <div id="wt1-ch4b-inspector" class="wt1-tool-panel space-y-3" aria-live="polite">
          <div class="wt1-callout-head">
            <span class="wt1-badge wt1-badge-primary font-mono" id="wt1-tool-name">{_esc(init_tool["title"])}</span>
            <strong class="text-sm" id="wt1-tool-role">{_esc(init_tool["role"])}</strong>
          </div>
          <p class="text-sm wt1-muted" id="wt1-tool-plain">Tabulates every aligned segment vector across the active children, assigns deterministic IDs (<span class="font-mono">csu-*</span> per word unit, <span class="font-mono">csp-*</span> across the whole lexicon), and runs two-sided Fisher exact tests (alpha = 0.05) over single tokens and 19 built-in IPA natural classes to spot statistically significant conditioned splits.</p>
          <p class="text-sm wt1-fg" id="wt1-tool-why"><strong>Why deterministic?</strong> {_esc(init_tool["why_harness"])}</p>
          <pre class="wt1-code-block" id="wt1-tool-json"><code>{_esc(init_tool["preview"])}</code></pre>
        </div>

        <details class="wt1-details">
          <summary class="wt1-details-summary">Under the Hood: Fisher Exact Screening &amp; the 19 Built-In IPA Classes</summary>
          <div class="wt1-details-body space-y-2">
            <p>
              To alert the LLM when two correspondence patterns might actually be a single conditioned phoneme
              split, <span class="font-mono">summarize_correspondences</span> evaluates a two-sided
              <strong>Fisher exact test</strong> over support-unit counts <span class="font-mono">[[a, att_a - a], [b, att_b - b]]</span>
              across adjacent segments (<span class="font-mono">DEFAULT_CONTEXT_ASSOCIATION_ALPHA = 0.05</span>):
            </p>
            <p class="font-mono text-xs wt1-code-inline">
              p = sum_&#123;num &lt;= obs_num&#125; [ C(col0, x) * C(col1, row0 - x) ] / C(total, row0)
            </p>
            <p>
              Candidates are tested against single tokens and the <strong>19 built-in IPA natural classes</strong>
              (<span class="font-mono">STOP</span>, <span class="font-mono">NASAL</span>, <span class="font-mono">FRICATIVE</span>,
              <span class="font-mono">AFFRICATE</span>, <span class="font-mono">LIQUID</span>, <span class="font-mono">GLIDE</span>,
              <span class="font-mono">VOWEL</span>, <span class="font-mono">SONORANT</span>, <span class="font-mono">LABIAL</span>,
              <span class="font-mono">CORONAL</span>, <span class="font-mono">DORSAL</span>, <span class="font-mono">LARYNGEAL</span>,
              <span class="font-mono">FRONT_VOWEL</span>, <span class="font-mono">BACK_VOWEL</span>, <span class="font-mono">HIGH_VOWEL</span>,
              <span class="font-mono">LOW_VOWEL</span>, <span class="font-mono">ROUND_VOWEL</span>, <span class="font-mono">VOICED_OBSTRUENT</span>,
              <span class="font-mono">VOICELESS_OBSTRUENT</span>) using the <span class="font-mono">P2-Slim</span> conditioning DSL
              (<span class="font-mono">_ &#123;i, e&#125;</span>, <span class="font-mono">$CLASS_ID</span>, <span class="font-mono">#</span> boundaries; negation <span class="font-mono">!</span> is forbidden).
            </p>
          </div>
        </details>
      </section>

      <!-- 4C -->
      <section class="wt1-subcard space-y-4" aria-labelledby="wt1-ch4c-title">
        <div class="wt1-sub-kicker">4C · Regularity by Construction</div>
        <h3 id="wt1-ch4c-title" class="wt1-card-title">Interactive Micro-Sandbox 2: Predicting Rules, Not Words</h3>
        <p class="wt1-prose-p">
          Asking an LLM to output <span class="font-mono">*proto-forms</span> directly invites invisible,
          word-by-word inconsistency. Instead, our harness forces the model to commit explicit correspondence
          claims (<span class="font-mono">csu-*</span> / <span class="font-mono">csp-*</span> with
          <span class="font-mono">P2-Slim</span> conditions), then runs a deterministic compiler to assemble
          every word. Compare all four regimes on an anonymized 5-word blind set (modeled on
          <span class="font-mono">R04</span>/<span class="font-mono">R06</span> diagnostic suites):
        </p>

        <div class="wt1-btn-grid" role="group" aria-label="Rule assembly hypothesis selector">
          {"".join(mode_btns)}
        </div>

        <div id="wt1-ch4c-status" class="wt1-callout space-y-2" aria-live="polite">
          <div class="wt1-callout-head">
            <span class="wt1-badge wt1-badge-success" id="wt1-asm-badge">{_esc(init_mode["badge"])}</span>
            <span class="font-mono text-xs wt1-muted" id="wt1-asm-guard">{_esc(init_mode["guard_status"])}</span>
          </div>
          <p class="text-sm wt1-muted" id="wt1-asm-summary">{_esc(init_mode["summary"])}</p>
          <div class="wt1-telemetry-row">
            <div class="wt1-telemetry-pill">
              <span class="wt1-telemetry-k">Unaccounted Columns</span>
              <span class="wt1-telemetry-v font-mono" id="wt1-asm-unacc">{_esc(init_mode["unaccounted_rate"])}</span>
            </div>
            <div class="wt1-telemetry-pill">
              <span class="wt1-telemetry-k">Traceability</span>
              <span class="wt1-telemetry-v" id="wt1-asm-trace">{_esc(init_mode["traceability"])}</span>
            </div>
          </div>
        </div>

        <div class="wt1-mini-panel space-y-1.5">
          <div class="wt1-micro-label">Committed Hypothesis Rules (<span class="font-mono">stored-hypothesis</span>):</div>
          <ul class="wt1-rule-list font-mono" id="wt1-asm-rules">{init_rules_html}</ul>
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
                <th scope="col">Rank-2 / Diagnostic</th>
              </tr>
            </thead>
            <tbody id="wt1-asm-tbody">{"".join(init_word_rows)}</tbody>
          </table>
        </div>
      </section>

      <!-- 4D -->
      <section class="wt1-subcard space-y-4" aria-labelledby="wt1-ch4d-title">
        <div class="wt1-sub-kicker">4D · Bottom-Up Tree Traversal</div>
        <h3 id="wt1-ch4d-title" class="wt1-card-title">Interactive Micro-Sandbox 3: Climbing the Phylogeny in Isolated Sessions</h3>
        <p class="wt1-prose-p">
          We never dump a 10-language family into one giant prompt. Instead, the harness traverses the
          tree strictly bottom-up in post-order. Every internal node opens in a <strong>brand-new isolated
          session</strong> (<span class="font-mono">AgentContext</span> wiped clean), seeing only its
          active children's top-3 beam candidates (<span class="font-mono">--survey-child-beam-top-k 3</span>)
          and scoped outgroup witnesses. Step through the three stages on Polynesian:
        </p>

        <div class="wt1-btn-grid-3" role="group" aria-label="Tree traversal stage stepper">
          {"".join(stage_btns)}
        </div>

        <div class="wt1-grid-asym">
          <div class="wt1-figure wt1-figure-compact">
            <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Bottom-up Polynesian traversal diagram">
              <svg id="wt1-ch4d-tree-svg" viewBox="0 0 560 260" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch4d-svg-title">
                <title id="wt1-ch4d-svg-title">Polynesian bottom-up traversal across marquesic, central_eastern, and proto_polynesian</title>
                <!-- Rectangular Cladogram Edges -->
                <path d="M 64 135 H 126 V 52 H 396" class="wt1-svg-branch" />
                <path d="M 126 52 V 32 H 396" class="wt1-svg-branch" />
                <path d="M 126 52 V 72 H 396" class="wt1-svg-branch" />

                <path d="M 64 135 V 192 H 154" class="wt1-svg-branch" />
                <path d="M 154 192 V 104 H 396" class="wt1-svg-branch" />
                <path d="M 154 192 V 188 H 236" class="wt1-svg-branch" />

                <path d="M 236 188 V 146 H 314" class="wt1-svg-branch" />
                <path d="M 314 146 V 132 H 396" class="wt1-svg-branch" />
                <path d="M 314 146 V 162 H 396" class="wt1-svg-branch" />

                <path d="M 236 188 V 224 H 314" class="wt1-svg-branch" />
                <path d="M 314 224 V 206 H 396" class="wt1-svg-branch" />
                <path d="M 314 224 V 242 H 396" class="wt1-svg-branch" />

                <!-- 7 Leaf Tips -->
                <circle cx="396" cy="32" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Tongan" />
                <text x="406" y="36" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Tongan">Tongan</text>

                <circle cx="396" cy="72" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Niuean" />
                <text x="406" y="76" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Niuean">Niuean</text>

                <circle cx="396" cy="104" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Samoan" />
                <text x="406" y="108" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Samoan">Samoan</text>

                <circle cx="396" cy="132" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Hawaiian" />
                <text x="406" y="136" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Hawaiian">Hawaiian</text>

                <circle cx="396" cy="162" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="NorthMarquesan" />
                <text x="406" y="166" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="NorthMarquesan">N. Marquesan</text>

                <circle cx="396" cy="206" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Maori" />
                <text x="406" y="210" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Maori">Maori</text>

                <circle cx="396" cy="242" r="5" class="wt1-svg-dot-obs" data-wt1-tree-dot="Tahitian" />
                <text x="406" y="246" font-size="12" class="wt1-svg-fg" data-wt1-tree-node="Tahitian">Tahitian</text>

                <!-- Internal Nodes -->
                <circle cx="126" cy="52" r="6.5" class="wt1-svg-dot-latent" data-wt1-tree-dot="tongic" />
                <text x="120" y="42" text-anchor="end" font-size="12" class="wt1-svg-muted" data-wt1-tree-node="tongic">tongic</text>

                <circle cx="154" cy="192" r="6.5" class="wt1-svg-dot-latent" data-wt1-tree-dot="nuclear_polynesian" />
                <text x="148" y="210" text-anchor="end" font-size="12" class="wt1-svg-muted" data-wt1-tree-node="nuclear_polynesian">nuclear_pn</text>

                <circle cx="236" cy="188" r="7" class="wt1-svg-dot-latent" data-wt1-tree-dot="central_eastern" />
                <text x="230" y="176" text-anchor="end" font-size="12" class="wt1-svg-muted" data-wt1-tree-node="central_eastern">central_east</text>

                <circle cx="314" cy="146" r="7.5" class="wt1-svg-dot-active" data-wt1-tree-dot="marquesic" />
                <text x="306" y="136" text-anchor="end" font-size="12" font-weight="700" class="wt1-svg-primary" data-wt1-tree-node="marquesic">marquesic</text>

                <circle cx="314" cy="224" r="7.5" class="wt1-svg-dot-active" data-wt1-tree-dot="tahitic" />
                <text x="306" y="240" text-anchor="end" font-size="12" font-weight="700" class="wt1-svg-primary" data-wt1-tree-node="tahitic">tahitic</text>

                <circle cx="64" cy="135" r="8" class="wt1-svg-dot-latent" data-wt1-tree-dot="proto_polynesian" />
                <text x="64" y="118" text-anchor="middle" font-size="12" font-weight="700" class="wt1-svg-muted" data-wt1-tree-node="proto_polynesian">proto_pn</text>
              </svg>
            </div>
            <figcaption class="wt1-figcaption">
              <strong>Figure 4.2 — Bottom-up isolated traversal.</strong> Blue = active node(s); green = direct children feeding top-3 beams; grey = outgroup/unvisited nodes.
            </figcaption>
          </div>

          <div class="wt1-callout space-y-3" id="wt1-ch4d-panel" aria-live="polite">
            <h4 class="wt1-card-title text-sm" id="wt1-tree-headline">Leaf taxa feed lower clades; each clade runs in its own clean session.</h4>
            <p class="text-sm wt1-muted" id="wt1-tree-detail">At <span class="font-mono">marquesic</span> (Hawaiian hoʔo+lono + NorthMarquesan ʔono), the model only observes its two active children plus optional outgroups via <span class="font-mono">polarize</span>. Using <span class="font-mono">--survey-child-beam-top-k 3</span>, it emits a normalized candidate distribution (ln p &lt;= 0) for the parent node instead of a brittle 1-best string.</p>
            <div class="wt1-mini-panel space-y-1.5">
              <div class="wt1-micro-label">Emitted Candidate Beam (Concept <span class="font-mono">1408 HEAR</span>):</div>
              <div id="wt1-tree-beam" class="space-y-1">{init_beam_html}</div>
            </div>
            <div class="space-y-1">
              <div class="wt1-micro-label">Strict Session Isolation Checklist:</div>
              <ul class="wt1-list text-xs wt1-muted" id="wt1-tree-iso">{init_iso_html}</ul>
            </div>
          </div>
        </div>

        <details class="wt1-details">
          <summary class="wt1-details-summary">Under the Hood: Normalized Beam Scores (ln p &lt;= 0) &amp; P3 Cladistic Ties</summary>
          <div class="wt1-details-body space-y-2">
            <p>
              For each concept, the deterministic assembler evaluates candidate tuples across child beams
              and sums column log-masses (committed columns contribute <span class="font-mono">ln(confidence)</span>;
              retained residue contributes <span class="font-mono">ln(0.25)</span>). Before storing the parent
              beam, <span class="font-mono">normalize_and_prune</span> shifts by the LogSumExp normalizer:
            </p>
            <p class="font-mono text-xs wt1-code-inline">
              log_score_j = min(0.0, score_j - logsumexp(scores[:beam_width])) &lt;= 0
            </p>
            <p>
              Read this as: every beam candidate is a calibrated log-posterior probability (<span class="font-mono">p_j = exp(log_score_j)</span>),
              never an unnormalized raw sum—checked empirically across all <span class="font-mono">1,803</span> beam candidates in <span class="font-mono">B10b</span> (<span class="font-mono">0</span> values above <span class="font-mono">0.0</span>).
              At a binary node (<span class="font-mono">d = 2</span>), when a peripheral affix occurs in only one branch,
              <span class="font-mono">P3 cladistic_tie</span> assigns <span class="font-mono">ln((d - 1)/d) = ln(0.5)</span> to dropping
              the affix and <span class="font-mono">ln(0.5) - 1e-4</span> (<span class="font-mono">STEM_FIRST_TIE_BREAK_EPSILON</span>) to keeping it,
              making both candidates tie at <span class="font-mono">0.5000 / 0.5000</span> while deterministically placing the bare stem at rank 1.
            </p>
          </div>
        </details>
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
    <article id="wt1-ch5" data-wt-chapter="wt1-ch5" class="wt-chapter wt1-chapter space-y-6">
      <header class="wt1-ch-header">
        <span class="wt1-ch-num">Chapter 05</span>
        <h2 class="wt1-ch-title">The Pretraining Contamination Trap (And Why We Needed SynthPhylo)</h2>
      </header>

      <div class="wt1-prose space-y-3">
        <p>
          Remember how you recognized the Polynesian words in Chapter 1? In our live
          <span class="font-mono">B10b</span> benchmark runs using <span class="font-mono">gemini-3.8-flash</span>
          (under the full <span class="font-mono">stored-hypothesis</span>, <span class="font-mono">P2-Slim</span>,
          <span class="font-mono">P3</span>, and <span class="font-mono">--survey-child-beam-top-k 3</span>
          harness), <strong>the LLM recognized the families too</strong>.
        </p>
        <p>
          Inspecting the committed rationales and confidence histograms exposes a fundamental scientific
          measurement failure: on published datasets, pretraining recall masquerades as diachronic inference.
        </p>
      </div>

      <!-- Panel A: Memorization Leakage -->
      <div class="wt1-card space-y-4">
        <div class="space-y-1">
          <div class="wt1-sub-kicker">Empirical Evidence 1 · B10b Rationale Audit</div>
          <h3 class="wt1-card-title">Textbook Proto-Forms, Ethnonyms &amp; Contact Histories Leaked from Pretraining</h3>
          <p class="text-sm wt1-muted">
            Even though input payloads contained zero textbook notes or alternate language names,
            <strong>34.6% (47 / 136)</strong> of Burmish and <strong>14.4% (27 / 187)</strong> of
            Polynesian <span class="font-mono">approved_shared_claims</span> cited outside historical facts.
          </p>
        </div>

        <div class="wt1-figure wt1-figure-compact">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="B10b rationale leakage rates bar chart">
            <svg viewBox="0 0 560 132" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch5a-svg-title">
              <title id="wt1-ch5a-svg-title">Share of committed shared claims citing external memorized facts in B10b</title>
              <!-- Axis baseline -->
              <line x1="150" y1="22" x2="150" y2="96" class="wt1-svg-axis" />
              <line x1="150" y1="96" x2="520" y2="96" class="wt1-svg-axis" />
              <!-- Grid ticks 0%, 20%, 40% (width 300px = 50% -> 6px per 1%) -->
              <text x="150" y="114" text-anchor="middle" font-size="12" class="wt1-svg-muted">0%</text>
              <line x1="270" y1="22" x2="270" y2="96" class="wt1-svg-grid" />
              <text x="270" y="114" text-anchor="middle" font-size="12" class="wt1-svg-muted">20%</text>
              <line x1="390" y1="22" x2="390" y2="96" class="wt1-svg-grid" />
              <text x="390" y="114" text-anchor="middle" font-size="12" class="wt1-svg-muted">40%</text>

              <!-- Burmish 34.6% (34.6 * 6 = 207.6px) -->
              <text x="142" y="47" text-anchor="end" font-size="13" font-weight="600" class="wt1-svg-fg">Burmish (B10b)</text>
              <rect x="150" y="30" width="207.6" height="24" rx="4" class="wt1-svg-bar-warn" />
              <text x="366" y="47" font-size="12" font-weight="700" class="wt1-svg-fg">34.6% (47 / 136 claims)</text>

              <!-- Polynesian 14.4% (14.4 * 6 = 86.4px) -->
              <text x="142" y="81" text-anchor="end" font-size="13" font-weight="600" class="wt1-svg-fg">Polynesian (B10b)</text>
              <rect x="150" y="64" width="86.4" height="24" rx="4" class="wt1-svg-bar-primary" />
              <text x="244" y="81" font-size="12" font-weight="700" class="wt1-svg-fg">14.4% (27 / 187 claims)</text>
            </svg>
          </div>
          <figcaption class="wt1-figcaption">
            <strong>Figure 5.1 — Memorization leakage rate in <span class="font-mono">B10b</span> (<span class="font-mono">gemini-3.8-flash</span>).</strong> Bars show exact counts of committed <span class="font-mono">approved_shared_claims</span> citing external proto-forms, ethnonyms, or borrowing histories not present in the input table.
          </figcaption>
        </div>

        <div class="space-y-2">
          <div class="wt1-micro-label">Inspect verbatim <span class="font-mono">B10b</span> leakage exhibits:</div>
          <div class="wt1-pill-strip" role="group" aria-label="B10b verbatim leakage exhibits">
            {"".join(exhibit_pills)}
          </div>
        </div>

        <div id="wt1-ch5-exhibit" class="wt1-callout space-y-2" aria-live="polite">
          <div class="wt1-callout-head">
            <span class="wt1-badge wt1-badge-error" id="wt1-ex-tag">{_esc(init_ex["defect_tag"])}</span>
            <span class="font-mono text-xs wt1-muted" id="wt1-ex-scope">{_esc(init_ex["scope"])}</span>
          </div>
          <blockquote class="wt1-quote font-mono text-xs sm:text-sm" id="wt1-ex-quote">{_esc(init_ex["quote"])}</blockquote>
          <p class="text-sm wt1-muted" id="wt1-ex-exp">In <span class="font-mono">realign</span> and <span class="font-mono">commit_reconstruction</span>, <span class="font-mono">gemini-3.8-flash</span> cited textbook <span class="font-mono">PPn *loŋo</span> and Hawaiian causative morphology <span class="font-mono">ho&#39;o-</span> (<span class="font-mono">*faka-loŋo</span>). Ironically, the benchmark&#39;s verified dataset target is <span class="font-mono">*roŋo</span> (<span class="font-mono">[&#39;r&#39;, &#39;o&#39;, &#39;ŋ&#39;, &#39;o&#39;]</span>)—proving the model recited standard literature from memory rather than deriving the form strictly from input columns.</p>
        </div>
      </div>

      <!-- Panel B: Confidence Calibration Collapse -->
      <div class="wt1-card space-y-4">
        <div class="wt1-card-head">
          <div>
            <div class="wt1-sub-kicker">Empirical Evidence 2 · Confidence Distribution</div>
            <h3 class="wt1-card-title">Confidence Calibration Collapse on Familiar Families vs. Blind Synthetic Trees</h3>
          </div>
          <div class="wt1-seg-toggle" role="group" aria-label="Confidence comparison dataset">
            {"".join(conf_btns)}
          </div>
        </div>

        <div class="wt1-figure wt1-figure-compact">
          <div class="wt1-svg-scroll" tabindex="0" role="region" aria-label="Commitment confidence distribution chart">
            <svg id="wt1-ch5b-svg" viewBox="0 0 560 258" class="wt1-svg wt1-svg-wide" role="img" aria-labelledby="wt1-ch5b-svg-title">
              <title id="wt1-ch5b-svg-title">Confidence bin shares comparing B10b real families against blind synthetic R04</title>
            </svg>
          </div>
          <figcaption class="wt1-figcaption" id="wt1-ch5b-caption">
            <strong>Figure 5.2 — Scalar confidence collapse.</strong> <span id="wt1-ch5b-cap-text">Real families (<span class="font-mono">B10b</span>: Burmish + Polynesian, N = 1,640 commitments) vs. anonymized synthetic Stage C tree (<span class="font-mono">R04</span>, N = 57 commitments), both run on <span class="font-mono">gemini-3.8-flash</span>. On familiar families, 0.0% of commitments drop below 0.90; on blind trees, true unresolved ties separate cleanly at 0.50 (4/57 = 7.0%).</span>
            <span class="block mt-1 text-xs wt1-muted" id="wt1-ch5b-footnote">*In <span class="font-mono">R03</span> Stage A (<span class="font-mono">gemini-3.8-flash</span>, N=10 claims), 70.0% (7/10) landed at 0.70 and 30.0% (3/10) at 0.90.</span>
          </figcaption>
        </div>
      </div>

      <!-- Structural Blind Spots -->
      <div class="wt1-card wt1-card-soft space-y-3">
        <h3 class="wt1-card-title">Three Structural Blind Spots of Published Comparative Benchmarks</h3>
        <div class="wt1-grid-3">
          <div class="wt1-mini-panel space-y-1">
            <div class="wt1-badge wt1-badge-primary">1. Missing Internal Truth</div>
            <p class="text-sm wt1-muted">
              <span class="font-mono">polynesian.json</span> has <strong>0</strong> gold proto-forms at its 6 intermediate internal nodes; <span class="font-mono">burmish.json</span> relies on Old Burmese (<span class="font-mono">N=37</span>) only as a provisional proxy for <span class="font-mono">burmic</span>.
            </p>
          </div>
          <div class="wt1-mini-panel space-y-1">
            <div class="wt1-badge wt1-badge-primary">2. Pre-Filtered Cognacy</div>
            <p class="text-sm wt1-muted">
              Standard benchmarks filter down to <span class="font-mono">fully_cognate_with_target</span>, stripping away lexical turnover, non-cognate lookalikes, and <span class="font-mono">38,509</span> <span class="font-mono">Loan=true</span> rows across <em>Lexibank</em>.
            </p>
          </div>
          <div class="wt1-mini-panel space-y-1">
            <div class="wt1-badge wt1-badge-primary">3. Unannotated Units &amp; Tones</div>
            <p class="text-sm wt1-muted">
              All <span class="font-mono">46/46</span> Polynesian gold concepts lack piece-level cognate annotations, and Burmish abstract tone categories (<span class="font-mono">¹–⁴</span>) misalign with surface Chao contours (<span class="font-mono">0/54</span> full-symbol exact vs. <span class="font-mono">11/54</span> suprasegmental-stripped).
            </p>
          </div>
        </div>
      </div>

      <details class="wt1-details">
        <summary class="wt1-details-summary">Under the Hood: Full B10b Scorecard (gemini-3.8-flash)</summary>
        <div class="wt1-details-body space-y-3">
          <p>
            Across <span class="font-mono">10/10</span> committed internal nodes (<span class="font-mono">1,640</span> commitments,
            <span class="font-mono">323</span> shared claims, <span class="font-mono">0 / 1,803</span> positive beam log-scores),
            surface accuracy diverges sharply by notation and contamination level:
          </p>
          <div class="wt1-table-wrap" tabindex="0" role="region" aria-label="B10b benchmark scorecard">
            <table class="wt1-table wt1-table-compact">
              <thead>
                <tr>
                  <th scope="col">Benchmark Node</th>
                  <th scope="col">Top-1 Exact</th>
                  <th scope="col">Beam-5 Exact</th>
                  <th scope="col">Mean Top NED</th>
                  <th scope="col">Supraseg.-Stripped Top-1</th>
                  <th scope="col">Root Unaccounted</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row" class="font-mono">proto_burmish (N=54)</th>
                  <td class="font-mono">0/54 (0.0%)</td>
                  <td class="font-mono">2/54 (3.70%)</td>
                  <td class="font-mono">0.6362</td>
                  <td class="font-mono">11/54 (20.37%)</td>
                  <td class="font-mono">36.1% (88/244)</td>
                </tr>
                <tr>
                  <th scope="row" class="font-mono">burmic proxy (N=37)</th>
                  <td class="font-mono">1/37 (2.70%)</td>
                  <td class="font-mono">1/37 (2.70%)</td>
                  <td class="font-mono">0.7033</td>
                  <td class="font-mono">1/37 (2.70%)</td>
                  <td class="font-mono">—</td>
                </tr>
                <tr>
                  <th scope="row" class="font-mono">proto_polynesian (N=46)</th>
                  <td class="font-mono">30/46 (65.22%)</td>
                  <td class="font-mono">34/46 (73.91%)</td>
                  <td class="font-mono">0.1535</td>
                  <td class="font-mono">30/46 (0.1400 NED)</td>
                  <td class="font-mono">16.6% (36/217)</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p class="text-xs wt1-muted">
            To measure genuine comparative inference—and separate theoretical non-identifiability from algorithmic error—we must synthesize fresh, unmemorizable language families forward from a known ground-truth vault.
          </p>
        </div>
      </details>

      <!-- Full-width transition card to Part II -->
      <div class="wt1-cta-card">
        <div class="space-y-1.5">
          <div class="wt1-sub-kicker">Next · Part II of Walkthrough</div>
          <h3 class="wt1-cta-title">Solving the Measurement Problem by Running History Forward</h3>
          <p class="text-sm wt1-muted">
            Explore how <span class="font-mono">SynthPhylo v0.4</span> anchors priors to <em>Index Diachronica</em>, <em>PHOIBLE</em>, and <em>Lexibank</em>, evolves whole families on a chronological grid, seals internal truth, and computes exact mathematical identifiability.
          </p>
        </div>
        <button type="button" data-wt-nav="part-2" class="wt1-cta-btn">
          Continue to Part II: Evolving De-Contaminated Language Families (SynthPhylo v0.4) &#8594;
        </button>
      </div>
    </article>
    """


def render_part1_html() -> str:
    """Return full HTML markup for Part I (5 interactive chapters)."""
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
        '<div id="wt1-root" class="wt1-root space-y-10 sm:space-y-14">\n'
        '  <div class="wt1-intro-banner">\n'
        '    <span class="wt1-badge wt1-badge-primary">Part I · Unsupervised LLM Harness</span>\n'
        '    <span class="text-xs sm:text-sm wt1-muted">~4 min interactive flow · Tap controls to test hypotheses · Expand "Under the Hood" drawers for math &amp; schema details</span>\n'
        "  </div>\n"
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
  line-height: 1.6;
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
#wt1-root p,
#wt1-root li {
  text-wrap: pretty;
  min-width: 0;
}
#wt1-root code,
#wt1-root .font-mono {
  overflow-wrap: anywhere;
}

.wt1-intro-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.65rem;
  padding: 0.75rem 1rem;
  border-radius: 0.75rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  min-width: 0;
}

.wt1-chapter {
  min-width: 0;
  max-width: 100%;
}
.wt1-ch-header {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  padding-bottom: 0.5rem;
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
  font-size: clamp(1.25rem, 2.5vw, 1.65rem);
  font-weight: 700;
  line-height: 1.25;
}

.wt1-prose {
  font-size: 0.95rem;
  color: var(--foreground);
}
.wt1-prose-p {
  margin: 0;
  font-size: 0.95rem;
  color: var(--foreground);
}
.wt1-muted {
  color: var(--muted-foreground);
}
.wt1-fg {
  color: var(--foreground);
}
.wt1-list {
  margin: 0;
  padding-left: 1.25rem;
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.45rem;
}

.wt1-card,
.wt1-subcard {
  border-radius: 0.875rem;
  border: 1px solid var(--border);
  background: var(--card);
  padding: 1rem;
  min-width: 0;
}
@media (min-width: 640px) {
  .wt1-card,
  .wt1-subcard {
    padding: 1.25rem;
  }
}
.wt1-card-soft {
  background: var(--content);
}
.wt1-card-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.75rem;
}
.wt1-card-title {
  margin: 0;
  font-size: 1rem;
  font-weight: 700;
  line-height: 1.35;
}
.wt1-card-sub {
  margin: 0.25rem 0 0;
  font-size: 0.85rem;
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
  font-size: max(12px, 0.8rem);
  font-weight: 600;
  color: var(--muted-foreground);
}

.wt1-grid-2 {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.875rem;
}
.wt1-grid-3 {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.875rem;
}
.wt1-grid-asym {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 1rem;
  align-items: start;
}
.wt1-grid-2 > *,
.wt1-grid-3 > *,
.wt1-grid-asym > * {
  min-width: 0;
}
@media (min-width: 768px) {
  .wt1-grid-2 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .wt1-grid-3 {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}
@media (min-width: 1024px) {
  .wt1-grid-asym {
    grid-template-columns: minmax(0, 1.12fr) minmax(0, 0.88fr);
  }
}

.wt1-mini-panel {
  border-radius: 0.625rem;
  border: 1px solid var(--card-border);
  background: var(--content);
  padding: 0.75rem;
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
  gap: 0.35rem;
  padding: 0.25rem;
  border-radius: 0.625rem;
  border: 1px solid var(--border);
  background: var(--content);
}
.wt1-btn-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.45rem;
}
.wt1-btn-grid-3 {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.45rem;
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
  font-size: max(12px, 0.82rem);
  font-weight: 600;
  padding: 0.45rem 0.75rem;
  text-align: left;
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}
.wt1-toggle-btn:hover {
  background: var(--accent);
}
.wt1-toggle-btn[aria-pressed="true"] {
  background: var(--primary);
  border-color: var(--primary);
  color: var(--primary-foreground);
}

.wt1-pill-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
}
.wt1-pill-btn {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  max-inline-size: 100%;
  gap: 0.3rem;
  padding: 0.35rem 0.65rem;
  border-radius: 9999px;
  border: 1px solid var(--border);
  background: var(--content);
  color: var(--foreground);
  font-size: max(12px, 0.8rem);
  font-weight: 600;
}
.wt1-pill-btn:hover {
  background: var(--accent);
}
.wt1-pill-btn[aria-pressed="true"] {
  border-color: var(--primary);
  background: color-mix(in srgb, var(--primary) 16%, transparent);
  color: var(--primary);
  box-shadow: inset 0 0 0 1px var(--primary);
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

/* Badges */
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

/* Callouts & Quotes */
.wt1-callout,
.wt1-tool-panel {
  border-radius: 0.75rem;
  border: 1px solid var(--card-border);
  border-left: 4px solid var(--primary);
  background: var(--content);
  padding: 0.85rem 1rem;
  min-width: 0;
}
.wt1-callout-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}
.wt1-quote {
  margin: 0;
  padding: 0.55rem 0.75rem;
  border-radius: 0.5rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  color: var(--code-foreground);
}
.wt1-wink {
  margin: 0;
  font-size: 0.82rem;
  color: var(--muted-foreground);
  border-top: 1px dashed var(--border);
  padding-top: 0.6rem;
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
  font-size: max(12px, 0.84rem);
}
.wt1-table thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  background: var(--sidebar);
  color: var(--muted-foreground);
  font-size: max(12px, 0.75rem);
  font-weight: 700;
  padding: 0.55rem 0.65rem;
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
.wt1-table tbody th,
.wt1-table tbody td {
  padding: 0.55rem 0.65rem;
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
  min-width: 1.55rem;
  padding: 0.15rem 0.35rem;
  border-radius: 0.375rem;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--foreground);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: max(12px, 0.82rem);
  font-weight: 700;
}
.wt1-seg-btn:hover {
  border-color: var(--primary);
  background: var(--accent);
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

.wt1-proto-cell {
  min-width: 11.5rem;
}
.wt1-proto-chip {
  display: inline-block;
  padding: 0.15rem 0.45rem;
  border-radius: 0.375rem;
  border: 1px solid var(--border);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: max(12px, 0.82rem);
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
  margin-top: 0.2rem;
  font-size: max(12px, 0.78rem);
  line-height: 1.35;
  color: var(--muted-foreground);
}

/* Telemetry & Code */
.wt1-telemetry-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
}
.wt1-telemetry-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.35rem 0.65rem;
  border-radius: 0.5rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  font-size: max(12px, 0.8rem);
}
.wt1-telemetry-k {
  color: var(--muted-foreground);
}
.wt1-telemetry-v {
  font-weight: 700;
  color: var(--foreground);
}
.wt1-rule-list {
  margin: 0;
  padding-left: 1.2rem;
  font-size: max(12px, 0.8rem);
  color: var(--code-foreground);
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.25rem;
}
.wt1-code-block {
  margin: 0;
  padding: 0.75rem;
  border-radius: 0.5rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  color: var(--code-foreground);
  font-size: max(12px, 0.8rem);
  line-height: 1.45;
  overflow-x: auto;
  overscroll-behavior-x: contain;
}
.wt1-code-inline {
  padding: 0.4rem 0.6rem;
  border-radius: 0.4rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  color: var(--code-foreground);
}

.wt1-beam-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.35rem 0.55rem;
  border-radius: 0.45rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  font-size: 0.82rem;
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
  margin-top: 0.5rem;
  font-size: 0.8rem;
  line-height: 1.45;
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
  min-width: 520px;
}
@media (min-width: 640px) {
  .wt1-svg-wide {
    min-width: 0;
  }
}

.wt1-svg-fg {
  fill: var(--foreground);
}
.wt1-svg-muted {
  fill: var(--muted-foreground);
}
.wt1-svg-primary {
  fill: var(--primary);
}
.wt1-svg-mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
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
.wt1-svg-line-muted {
  stroke: var(--muted-foreground);
  stroke-width: 1.75;
}
.wt1-svg-line-primary {
  stroke: var(--primary);
  stroke-width: 2.25;
}
.wt1-svg-arrow-muted {
  fill: var(--muted-foreground);
}
.wt1-svg-arrow-primary {
  fill: var(--primary);
}
.wt1-svg-branch {
  fill: none;
  stroke: var(--border);
  stroke-width: 2;
}
.wt1-svg-dot-obs {
  fill: var(--foreground);
}
.wt1-svg-dot-known {
  fill: var(--success);
  stroke: var(--card);
  stroke-width: 1.5;
}
.wt1-svg-dot-latent {
  fill: var(--card);
  stroke: var(--muted-foreground);
  stroke-width: 2;
}
.wt1-svg-dot-active {
  fill: var(--primary);
  stroke: var(--card);
  stroke-width: 2;
}
.wt1-svg-axis {
  stroke: var(--muted-foreground);
  stroke-width: 1.25;
}
.wt1-svg-grid {
  stroke: var(--card-border);
  stroke-width: 1;
  stroke-dasharray: 3 3;
}
.wt1-svg-bar-warn {
  fill: var(--warning);
}
.wt1-svg-bar-primary {
  fill: var(--primary);
}
.wt1-svg-bar-real {
  fill: var(--chart-3);
}
.wt1-svg-bar-synth {
  fill: var(--chart-1);
}

/* Native <details> Accordions (modern-web-guidance compliant) */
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
  padding: 0.75rem 1rem;
  font-size: 0.875rem;
  font-weight: 700;
  color: var(--foreground);
  background: var(--card);
}
.wt1-details-summary::-webkit-details-marker {
  display: none;
}
.wt1-details-summary:hover {
  background: var(--accent);
}
.wt1-details-summary::before {
  content: "";
  inline-size: 0.65rem;
  block-size: 0.65rem;
  flex-shrink: 0;
  border-right: 2px solid currentColor;
  border-bottom: 2px solid currentColor;
  transform: rotate(-45deg);
  margin-right: 0.15rem;
}
.wt1-details[open] > .wt1-details-summary::before {
  transform: rotate(45deg);
}
@media (prefers-reduced-motion: no-preference) {
  .wt1-details-summary::before {
    transition: transform 0.2s ease;
  }
}
.wt1-details-body {
  padding: 0.9rem 1rem;
  border-top: 1px solid var(--card-border);
  font-size: 0.875rem;
  color: var(--foreground);
}

/* Transition CTA Card */
.wt1-cta-card {
  display: flex;
  flex-direction: column;
  gap: 1rem;
  padding: 1.25rem;
  border-radius: 0.875rem;
  border: 2px solid var(--primary);
  background: color-mix(in srgb, var(--primary) 8%, var(--card));
}
.wt1-cta-title {
  margin: 0;
  font-size: 1.125rem;
  font-weight: 700;
}
.wt1-cta-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  padding: 0.85rem 1.25rem;
  border-radius: 0.625rem;
  border: 1px solid var(--primary);
  background: var(--primary);
  color: var(--primary-foreground);
  font-size: 0.95rem;
  font-weight: 700;
  text-align: center;
  transition: opacity 0.15s ease;
}
.wt1-cta-btn:hover {
  opacity: 0.92;
}

/* Progressive scroll-entry reveal (always visible by default) */
.wt1-reveal {
  opacity: 1;
}
@media (prefers-reduced-motion: no-preference) {
  @supports ((animation-timeline: view()) and (animation-range: entry)) {
    @keyframes wt1-entry-reveal {
      entry 0% {
        opacity: 0.25;
        transform: translateY(10px);
      }
      entry 35%,
      exit 0% {
        opacity: 1;
        transform: translateY(0);
      }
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
  function esc(val) {
    if (val === null || val === undefined) return '';
    return String(val)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmtInline(val) {
    return esc(val).replace(/`([^`]+)`/g, '<span class="font-mono">$1</span>');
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
            '<span class="wt1-proto-chip wt1-proto-ok">' + esc(row.gold_ppn) + '</span>' +
            '<span class="wt1-proto-note">Recovered via regular vector correspondences (' + esc(row.cog_id) + ').</span>';
        } else {
          const v = row.majority_verdict;
          const vCls = v === 'ok_coincidental' ? 'wt1-proto-ok' : (v === 'tie' ? 'wt1-proto-tie' : 'wt1-proto-bad');
          cell.innerHTML =
            '<span class="wt1-proto-chip ' + vCls + '">' + esc(row.majority_guess) + '</span>' +
            '<span class="wt1-proto-note">' + esc(row.majority_note) + '</span>';
        }
      });

      const info = (DATA.polyCorrs && DATA.polyCorrs[ch1Corr]) || null;
      if (info) {
        const vecEl = root.querySelector('#wt1-ch1-corr-vec');
        const lblEl = root.querySelector('#wt1-ch1-corr-label');
        const bodyEl = root.querySelector('#wt1-ch1-corr-body');
        if (vecEl) vecEl.textContent = info.vector + ' \u2192 ' + info.proto;
        if (lblEl) lblEl.textContent = info.label;
        if (bodyEl) {
          bodyEl.textContent = ch1Mode === 'majority'
            ? info.majority_trap + ' ' + info.comparative_logic
            : info.comparative_logic;
        }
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
      if (rootLbl) rootLbl.textContent = isSup ? 'Root *PPn (80% gold)' : 'Root *PPn (0% gold)';
      const badgeEl = root.querySelector('#wt1-ch3-badge');
      const headEl = root.querySelector('#wt1-ch3-head');
      const descEl = root.querySelector('#wt1-ch3-desc');
      if (badgeEl) {
        badgeEl.className = 'wt1-badge ' + (isSup ? 'wt1-badge-warning' : 'wt1-badge-primary');
        badgeEl.textContent = isSup ? 'CIRCULAR FOR DISCOVERY' : 'BLIND INVERSE PROBLEM';
      }
      if (headEl) {
        headEl.textContent = isSup
          ? '80% Gold Proto-Forms Already Solved by Humans'
          : 'Zero Gold Proto-Forms: Only Daughter Tips + Tree';
      }
      if (descEl) {
        descEl.textContent = isSup
          ? 'The model sees hundreds of solved ancestral forms (*fale, *afi, *isu, *kutu...) and fits the remaining 20% test concepts. If no human linguist has solved the family yet, this setup cannot run.'
          : 'All internal nodes are unobserved latent variables. No within-family training pairs exist, and cross-family weights fail because /h/ reflects *f/*s in Hawaiian, *p in Japanese, *k in Germanic, and *s in Greek.';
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
    // Ch 4B: Harness Tool Explorer
    // -----------------------------------------------------------------------
    let ch4Tool = 'summarize_correspondences';
    function syncTool() {
      root.querySelectorAll('[data-wt1-tool]').forEach(btn => {
        btn.setAttribute('aria-pressed', btn.getAttribute('data-wt1-tool') === ch4Tool ? 'true' : 'false');
      });
      const t = (DATA.tools && DATA.tools[ch4Tool]) || null;
      if (!t) return;
      const nameEl = root.querySelector('#wt1-tool-name');
      const roleEl = root.querySelector('#wt1-tool-role');
      const plainEl = root.querySelector('#wt1-tool-plain');
      const whyEl = root.querySelector('#wt1-tool-why');
      const jsonEl = root.querySelector('#wt1-tool-json');
      if (nameEl) nameEl.textContent = t.title;
      if (roleEl) roleEl.textContent = t.role;
      if (plainEl) plainEl.innerHTML = fmtInline(t.plain_english);
      if (whyEl) whyEl.innerHTML = '<strong>Why deterministic?</strong> ' + fmtInline(t.why_harness);
      if (jsonEl) jsonEl.innerHTML = '<code>' + esc(t.preview) + '</code>';
    }
    root.querySelectorAll('[data-wt1-tool]').forEach(btn => {
      btn.addEventListener('click', () => {
        ch4Tool = btn.getAttribute('data-wt1-tool') || 'summarize_correspondences';
        syncTool();
      });
    });

    // -----------------------------------------------------------------------
    // Ch 4C: Rule-Committed Assembler vs. Direct Hallucination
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
      const sumEl = root.querySelector('#wt1-asm-summary');
      const unaccEl = root.querySelector('#wt1-asm-unacc');
      const traceEl = root.querySelector('#wt1-asm-trace');
      const rulesEl = root.querySelector('#wt1-asm-rules');
      const tbodyEl = root.querySelector('#wt1-asm-tbody');

      if (badgeEl) {
        badgeEl.className = 'wt1-badge wt1-badge-' + (m.badge_tone || 'primary');
        badgeEl.textContent = m.badge;
      }
      if (guardEl) guardEl.textContent = m.guard_status;
      if (sumEl) sumEl.textContent = m.summary;
      if (unaccEl) unaccEl.textContent = m.unaccounted_rate;
      if (traceEl) traceEl.textContent = m.traceability;
      if (rulesEl) {
        rulesEl.innerHTML = (m.rules || []).map(r => '<li>' + esc(r) + '</li>').join('');
      }
      if (tbodyEl) {
        const words = DATA.asmWords || [];
        const outs = m.outputs || [];
        tbodyEl.innerHTML = words.map((w, i) => {
          const o = outs[i] || { top1: '—', lnp: 'n/a', alt: '—', ok: false };
          const chipCls = o.ok ? 'wt1-proto-ok' : (m.badge_tone === 'warning' ? 'wt1-proto-tie' : 'wt1-proto-bad');
          return (
            '<tr>' +
            '<th scope="row"><span class="wt1-gloss">' + esc(w.gloss) + '</span> <span class="wt1-cid">' + esc(w.id) + '</span></th>' +
            '<td class="font-mono">' + esc(w.lang_a) + '</td>' +
            '<td class="font-mono">' + esc(w.lang_b) + '</td>' +
            '<td class="font-mono">' + esc(w.lang_c) + '</td>' +
            '<td><span class="wt1-proto-chip ' + chipCls + '">' + esc(o.top1) + '</span></td>' +
            '<td class="font-mono">' + esc(o.lnp) + '</td>' +
            '<td class="text-xs wt1-muted">' + esc(o.alt) + '</td>' +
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
    // Ch 4D: Bottom-Up Tree Traversal Stepper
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
          '<span class="font-mono font-bold">' + esc(b.cand) + '</span>' +
          '<span class="font-mono text-xs wt1-muted">P = ' + esc(b.prob) + ' · ln(p) = ' + esc(b.lnp) + '</span>' +
          '</div>'
        )).join('');
      }
      if (isoEl) {
        isoEl.innerHTML = (st.isolation || []).map(line => '<li>' + fmtInline(line) + '</li>').join('');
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
      const qEl = root.querySelector('#wt1-ex-quote');
      const expEl = root.querySelector('#wt1-ex-exp');
      if (tagEl) tagEl.textContent = ex.defect_tag;
      if (scopeEl) scopeEl.textContent = ex.scope;
      if (qEl) qEl.textContent = ex.quote;
      if (expEl) expEl.innerHTML = fmtInline(ex.explanation);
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

      const baseY = 200;
      const maxH = 122; // 80% max axis scale
      const yOf = pct => baseY - (Math.min(80, pct) / 80) * maxH;
      let inner = '<title id="wt1-ch5b-svg-title">Confidence bin shares comparing B10b real families against blind synthetic benchmarks</title>';

      // Two-row legend (prevents narrow clipping on long model names)
      inner += '<rect x="56" y="10" width="12" height="12" rx="2" class="wt1-svg-bar-real" />';
      inner += '<text x="74" y="21" font-size="12" font-weight="600" class="wt1-svg-fg">B10b Real Families (Burmish + Polynesian, N=1,640 commitments)</text>';
      inner += '<rect x="56" y="30" width="12" height="12" rx="2" class="wt1-svg-bar-synth" />';
      inner += '<text x="74" y="41" font-size="12" font-weight="600" class="wt1-svg-fg">' + esc(cfg.series_b_name) + '</text>';

      // Horizontal grid lines at 0, 20, 40, 60, 80%
      [0, 20, 40, 60, 80].forEach(tick => {
        const y = yOf(tick);
        inner += '<line x1="52" y1="' + y.toFixed(1) + '" x2="538" y2="' + y.toFixed(1) + '" class="' + (tick === 0 ? 'wt1-svg-axis' : 'wt1-svg-grid') + '" />';
        inner += '<text x="46" y="' + (y + 4).toFixed(1) + '" text-anchor="end" font-size="12" class="wt1-svg-muted">' + tick + '%</text>';
      });

      const bins = cfg.bins || [];
      const groupW = 94;
      const barW = 28;
      const barGap = 10;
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
      inner += '<text x="295" y="244" text-anchor="middle" font-size="12" class="wt1-svg-muted">Committed Confidence Scalar Bin (Real B10b collapses to &gt;= 0.90)</text>';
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
