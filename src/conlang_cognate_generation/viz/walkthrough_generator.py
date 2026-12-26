"""Interactive Part II visual-first walkthrough for SynthPhylo v0.4.

Generates the five-chapter causal visual walkthrough (``wt2-ch1`` .. ``wt2-ch5``)
showing how ``SynthPhylo v0.4`` synthesizes de-contaminated language families
with empirically grounded priors, 2D bounded Ornstein-Uhlenbeck geography,
four-tier diachronic phonology and tone CTMCs, dynamic variable-cell
morphology, co-evolving latent replacement pools, prestige-asymmetric borrowing,
perceptual fieldwork micro-noise, blind CLDF export, and the three-level Exact
Identifiability Oracle.

Strictly uses Python standard-library modules only (zero ``lingpy``,
``scipy``, ``matplotlib``, ``PIL``, ``pynini``, or ``numpy`` imports) and uses
only the host page's semantic theme tokens so both light and dark modes preserve
high contrast.
"""

from __future__ import annotations

import html
import json

PART2_CHAPTERS: tuple[dict[str, str], ...] = (
    {
        "id": "wt2-ch1",
        "number": "01",
        "short_label": "Empirical Priors",
        "title": "Empirical Typology Without Memorization",
    },
    {
        "id": "wt2-ch2",
        "number": "02",
        "short_label": "Space & Clocks",
        "title": "Phylogeny, 2D Geography & Icelandic Isolation",
    },
    {
        "id": "wt2-ch3",
        "number": "03",
        "short_label": "Sound & Tone",
        "title": "Multi-Tier Words, Natural Cascades & Tonogenesis",
    },
    {
        "id": "wt2-ch4",
        "number": "04",
        "short_label": "Morph & Loans",
        "title": "Dynamic Paradigms, Latent Pools & Stratified Borrowing",
    },
    {
        "id": "wt2-ch5",
        "number": "05",
        "short_label": "Noise & Oracle",
        "title": "Fieldwork Micro-Noise, Blind CLDF & The Identifiability Oracle",
    },
)


def get_part2_chapters() -> list[dict[str, str]]:
    """Return fresh mutable copies of the Part II chapter metadata records."""
    return [dict(ch) for ch in PART2_CHAPTERS]


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _chapter_header(chapter: dict[str, str], kicker: str, lead_html: str) -> str:
    """Render a compact chapter header with one crisp lead-in paragraph."""
    return (
        '<header class="wt2-ch-head space-y-2 pb-3 border-b border-[var(--card-border)]">\n'
        '  <div class="flex flex-wrap items-center gap-2">\n'
        f'    <span class="wt2-pill wt2-pill-primary font-mono">PART II · CHAPTER {_esc(chapter["number"])}</span>\n'
        f'    <span class="wt2-pill wt2-pill-muted">{_esc(kicker)}</span>\n'
        "  </div>\n"
        f'  <h2 class="text-xl sm:text-2xl font-bold tracking-tight text-[var(--foreground)]">{_esc(chapter["title"])}</h2>\n'
        f'  <p class="text-sm text-[var(--foreground)] max-w-3xl leading-relaxed">{lead_html}</p>\n'
        "</header>"
    )


def _compact_key_table(rows: tuple[tuple[str, str, str], ...]) -> str:
    """Render an ultra-compact 3-row key/formula table (zero prose paragraphs)."""
    body_rows = "\n".join(
        '      <tr class="border-t border-[var(--card-border)]">\n'
        f'        <th scope="row" class="py-1.5 pr-3 font-semibold text-[var(--foreground)] whitespace-nowrap align-top">{label}</th>\n'
        f'        <td class="py-1.5 pr-3 font-mono text-[var(--code-foreground)] align-top">{formula}</td>\n'
        f'        <td class="py-1.5 text-[var(--muted-foreground)] align-top">{role}</td>\n'
        "      </tr>"
        for label, formula, role in rows
    )
    return (
        '<div class="overflow-x-auto">\n'
        '  <table class="w-full text-left border-collapse text-xs leading-snug">\n'
        '    <thead><tr class="text-[var(--muted-foreground)] uppercase tracking-wider">\n'
        '      <th scope="col" class="pb-1.5 pr-3 font-semibold">Mechanism</th>\n'
        '      <th scope="col" class="pb-1.5 pr-3 font-semibold">Formula / Key</th>\n'
        '      <th scope="col" class="pb-1.5 font-semibold">Effect</th>\n'
        "    </tr></thead>\n"
        f"    <tbody>\n{body_rows}\n    </tbody>\n"
        "  </table>\n"
        "</div>"
    )


def _under_the_hood(summary_label: str, rows: tuple[tuple[str, str, str], ...]) -> str:
    """Render a compact native <details> key-table drawer (no headings in <summary>)."""
    return (
        '<details class="wt2-hood">\n'
        f'  <summary class="wt2-hood-summary"><span class="wt2-hood-tag">Key Formulas</span><span>{summary_label}</span></summary>\n'
        '  <div class="wt2-hood-body">\n'
        f"    {_compact_key_table(rows)}\n"
        "  </div>\n"
        "</details>"
    )


def _ch1_pipeline_svg() -> str:
    """Render the Ch. 1 empirical-priors-to-OPEN-blueprint causal funnel SVG."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-2.5">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="SynthPhylo v0.4 Empirical Priors to Dynamic Root Blueprint Pipeline">\n'
        '    <svg viewBox="0 0 600 236" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Causal funnel from five empirical linguistic databases to exposure-normalized priors, fresh N00 proto-root, and isolated CRN streams">\n'
        "      <defs>\n"
        '        <marker id="wt2-arr-grey" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--muted-foreground)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-arr-prim" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--primary)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-arr-c2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-2)" />\n'
        "        </marker>\n"
        "      </defs>\n"
        '      <text x="12" y="16" font-size="12" font-weight="700" fill="var(--muted-foreground)">1. EMPIRICAL DATABASES</text>\n'
        '      <text x="226" y="16" font-size="12" font-weight="700" fill="var(--primary)">2. FRESH ROOT N00</text>\n'
        '      <text x="424" y="16" font-size="12" font-weight="700" fill="var(--muted-foreground)">3. ISOLATED CRN STREAMS</text>\n'
        "\n"
        '      <rect x="12" y="28" width="184" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="47" font-size="13" font-weight="600" fill="var(--foreground)">Index Diachronica</text>\n'
        '      <text x="22" y="64" font-size="12" fill="var(--muted-foreground)">40 clades · 9,070 laws</text>\n'
        "\n"
        '      <rect x="12" y="80" width="184" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="99" font-size="13" font-weight="600" fill="var(--foreground)">BDPROTO &amp; PHOIBLE</text>\n'
        '      <text x="22" y="116" font-size="12" fill="var(--muted-foreground)">3,246 inventories</text>\n'
        "\n"
        '      <rect x="12" y="132" width="184" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="151" font-size="13" font-weight="600" fill="var(--foreground)">WALS 13A/12A · tono_db</text>\n'
        '      <text x="22" y="168" font-size="12" fill="var(--muted-foreground)">Tone &amp; syllable priors</text>\n'
        "\n"
        '      <rect x="12" y="184" width="184" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="203" font-size="13" font-weight="600" fill="var(--foreground)">Lexibank · WOLD · CLICS³</text>\n'
        '      <text x="22" y="220" font-size="12" fill="var(--muted-foreground)">2.47M forms · 75 clusters</text>\n'
        "\n"
        '      <path d="M 196 50 C 209 50, 209 88, 222 88" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        '      <path d="M 196 102 C 209 102, 209 110, 222 110" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        '      <path d="M 196 154 C 209 154, 209 140, 222 140" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        '      <path d="M 196 206 C 209 206, 209 166, 222 166" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        "\n"
        '      <rect x="226" y="54" width="156" height="142" rx="8" fill="var(--accent)" stroke="var(--primary)" stroke-width="2" />\n'
        '      <text x="238" y="78" font-size="13.5" font-weight="700" fill="var(--primary)">N00 Proto-Root</text>\n'
        '      <text x="238" y="100" font-size="12.5" fill="var(--foreground)">• Exposure priors</text>\n'
        '      <text x="238" y="121" font-size="12.5" fill="var(--foreground)">• C/V, tone &amp; morph</text>\n'
        '      <text x="238" y="142" font-size="12.5" fill="var(--foreground)">• CONCEPT_001..100</text>\n'
        '      <text x="238" y="163" font-size="12.5" fill="var(--foreground)">• 3× POOL_0001..300</text>\n'
        '      <text x="238" y="184" font-size="12" font-weight="600" fill="var(--primary)">SHA-256 CRN Seeds</text>\n'
        "\n"
        '      <path d="M 382 96 C 402 96, 402 74, 420 74" fill="none" stroke="var(--chart-2)" stroke-width="1.8" marker-end="url(#wt2-arr-c2)" />\n'
        '      <path d="M 382 152 C 402 152, 402 174, 420 174" fill="none" stroke="var(--primary)" stroke-width="1.8" marker-end="url(#wt2-arr-prim)" />\n'
        "\n"
        '      <rect x="424" y="38" width="164" height="72" rx="7" fill="var(--content)" stroke="var(--chart-2)" stroke-width="1.6" />\n'
        '      <text x="436" y="60" font-size="13" font-weight="700" fill="var(--chart-2)">Track A: Vertical Spine</text>\n'
        '      <text x="436" y="80" font-size="12" fill="var(--foreground)">Sound, tone, morph,</text>\n'
        '      <text x="436" y="97" font-size="12" fill="var(--foreground)">semantic replacement</text>\n'
        "\n"
        '      <rect x="424" y="136" width="164" height="74" rx="7" fill="var(--content)" stroke="var(--primary)" stroke-width="1.6" />\n'
        '      <text x="436" y="158" font-size="13" font-weight="700" fill="var(--primary)">Tracks B/C &amp; Export</text>\n'
        '      <text x="436" y="178" font-size="12" fill="var(--foreground)">Loans, 2.5% noise,</text>\n'
        '      <text x="436" y="195" font-size="12" fill="var(--foreground)">Blind CLDF + Oracle</text>\n'
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Empirical laws, zero memorized words.</strong> '
        'Bundled priors (746 KB) seed a fresh <code class="font-mono">N00</code> root across isolated SHA-256 random streams.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch1_priors_comparison_svg() -> str:
    """Render side-by-side comparison: uniform random noise vs exposure-normalized priors."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-2.5">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Comparison of uniform random transitions versus exposure-normalized Index Diachronica and PHOIBLE priors">\n'
        '    <svg viewBox="0 0 600 226" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Uniform random noise fires equal arrows from *p to invalid targets while exposure-normalized priors weight natural shifts b/f and h">\n'
        "      <defs>\n"
        '        <marker id="wt2-cmp-err" viewBox="0 0 10 10" refX="8.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--error)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-cmp-c2" viewBox="0 0 10 10" refX="8.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-2)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-cmp-prim" viewBox="0 0 10 10" refX="8.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--primary)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-cmp-grey" viewBox="0 0 10 10" refX="8.5" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--muted-foreground)" />\n'
        "        </marker>\n"
        "      </defs>\n"
        "\n"
        '      <!-- Left Panel: Uniform Random Noise -->\n'
        '      <rect x="10" y="10" width="282" height="206" rx="8" fill="var(--content)" stroke="var(--error)" stroke-width="1.5" />\n'
        '      <text x="151" y="32" text-anchor="middle" font-size="13" font-weight="700" fill="var(--error)">Uniform Random Noise (Broken)</text>\n'
        "\n"
        '      <circle cx="56" cy="110" r="22" fill="var(--card)" stroke="var(--border)" stroke-width="1.8" />\n'
        '      <text x="56" y="115" text-anchor="middle" font-size="15" font-family="monospace" font-weight="700" fill="var(--foreground)">*p</text>\n'
        "\n"
        '      <path d="M 78 103 L 198 59" fill="none" stroke="var(--error)" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#wt2-cmp-err)" />\n'
        '      <path d="M 78 107 L 198 93" fill="none" stroke="var(--error)" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#wt2-cmp-err)" />\n'
        '      <path d="M 78 113 L 198 127" fill="none" stroke="var(--error)" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#wt2-cmp-err)" />\n'
        '      <path d="M 78 117 L 198 161" fill="none" stroke="var(--error)" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#wt2-cmp-err)" />\n'
        "\n"
        '      <rect x="204" y="46" width="74" height="26" rx="6" fill="var(--card)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="241" y="63" text-anchor="middle" font-size="12" font-family="monospace" fill="var(--foreground)">ʒ · 25%</text>\n'
        '      <rect x="204" y="80" width="74" height="26" rx="6" fill="var(--card)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="241" y="97" text-anchor="middle" font-size="12" font-family="monospace" fill="var(--foreground)">ʕ · 25%</text>\n'
        '      <rect x="204" y="114" width="74" height="26" rx="6" fill="var(--card)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="241" y="131" text-anchor="middle" font-size="12" font-family="monospace" fill="var(--foreground)">m · 25%</text>\n'
        '      <rect x="204" y="148" width="74" height="26" rx="6" fill="var(--card)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="241" y="165" text-anchor="middle" font-size="12" font-family="monospace" fill="var(--foreground)">b · 25%</text>\n'
        '      <text x="151" y="199" text-anchor="middle" font-size="12" font-weight="700" fill="var(--error)">✗ Destroys phonetic typology</text>\n'
        "\n"
        '      <!-- Right Panel: Exposure-Normalized Priors -->\n'
        '      <rect x="308" y="10" width="282" height="206" rx="8" fill="var(--content)" stroke="var(--chart-2)" stroke-width="1.8" />\n'
        '      <text x="449" y="32" text-anchor="middle" font-size="13" font-weight="700" fill="var(--chart-2)">Index Diachronica + PHOIBLE</text>\n'
        "\n"
        '      <circle cx="352" cy="110" r="22" fill="var(--accent)" stroke="var(--chart-2)" stroke-width="2" />\n'
        '      <text x="352" y="115" text-anchor="middle" font-size="15" font-family="monospace" font-weight="700" fill="var(--foreground)">*p</text>\n'
        "\n"
        '      <path d="M 374 103 L 474 59" fill="none" stroke="var(--chart-2)" stroke-width="4.4" marker-end="url(#wt2-cmp-c2)" />\n'
        '      <path d="M 374 107 L 474 93" fill="none" stroke="var(--primary)" stroke-width="2.2" marker-end="url(#wt2-cmp-prim)" />\n'
        '      <path d="M 374 113 L 474 127" fill="none" stroke="var(--muted-foreground)" stroke-width="1.2" marker-end="url(#wt2-cmp-grey)" />\n'
        '      <path d="M 374 117 L 476 161" fill="none" stroke="var(--muted-foreground)" stroke-width="1" stroke-dasharray="2 3" />\n'
        "\n"
        '      <rect x="480" y="46" width="98" height="26" rx="6" fill="var(--card)" stroke="var(--chart-2)" stroke-width="1.8" />\n'
        '      <text x="529" y="63" text-anchor="middle" font-size="12" font-family="monospace" font-weight="700" fill="var(--chart-2)">b/f · high</text>\n'
        '      <rect x="480" y="80" width="98" height="26" rx="6" fill="var(--card)" stroke="var(--primary)" stroke-width="1.4" />\n'
        '      <text x="529" y="97" text-anchor="middle" font-size="12" font-family="monospace" fill="var(--primary)">h · med</text>\n'
        '      <rect x="480" y="114" width="98" height="26" rx="6" fill="var(--card)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="529" y="131" text-anchor="middle" font-size="12" font-family="monospace" fill="var(--muted-foreground)">m · rare</text>\n'
        '      <rect x="480" y="148" width="98" height="26" rx="6" fill="var(--card)" stroke="var(--border)" stroke-width="1.2" stroke-dasharray="3 2" />\n'
        '      <text x="529" y="165" text-anchor="middle" font-size="12" font-family="monospace" fill="var(--muted-foreground)">ʒ · ~0%</text>\n'
        '      <text x="449" y="199" text-anchor="middle" font-size="12" font-weight="700" fill="var(--chart-2)">✓ Normalized across 40 clades</text>\n'
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Exposure normalization fixes prevalence bias.</strong> '
        'Dividing rule counts by ancestor <code class="font-mono">PHOIBLE</code> frequency yields natural directional weights.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch1_html() -> str:
    ch = PART2_CHAPTERS[0]
    hood = _under_the_hood(
        "Exposure Beta(1,5) Priors, OPEN Blueprint &amp; CRN Streams",
        (
            ("Mutability w(s→t)", "[(chg+1)/(exp_c+6)] · smoothed target", "Normalizes segment frequency across 229 bound cascades"),
            ("OPEN Profile", "Dirichlet(0.5·α₀), WALS 12A/13A, BDPROTO", "Median 20C/8V; 58.3% atonal; 22/48/30% isol/aggl/fus"),
            ("Isolated CRN", "SHA-256('synthphylo-crn-v1', sys, br, key)", "Bit-for-bit paired streams across tree, laws, loans, noise"),
        ),
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Real Laws, Zero Memorization",
            (
                'Random symbol swaps (<code class="font-mono text-xs bg-[var(--secondary)] px-1 py-0.5 rounded">p &gt; ʒ</code>) destroy the phonetic naturalness reconstruction relies on. '
                '<code class="font-mono text-xs">SynthPhylo v0.4</code> extracts real transition priors from five cross-linguistic databases, then samples a brand-new proto-language (<code class="font-mono text-xs">N00</code>) with opaque IDs.'
            ),
        )
        + _ch1_pipeline_svg()
        + _ch1_priors_comparison_svg()
        + hood
        + "</article>"
    )


def _ch2_html() -> str:
    ch = PART2_CHAPTERS[1]
    sandbox_1 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb1-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Sandbox 1</div>\n'
        '      <h3 id="wt2-sb1-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">The Isolation &amp; Contact Simulator</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Toggle <code class="font-mono">L03</code> between Mainland contact and an Island jump, then scrub its branch duration.</p>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">\n'
        '    <div class="md:col-span-7 flex flex-wrap gap-2" role="group" aria-label="Habitat regime selector">\n'
        '      <button type="button" id="wt2-sb1-mainland" data-sb1-regime="mainland" aria-pressed="true" class="wt2-seg-btn wt2-seg-active flex-1 min-w-[140px]">Central Mainland Contact</button>\n'
        '      <button type="button" id="wt2-sb1-island" data-sb1-regime="island" aria-pressed="false" class="wt2-seg-btn flex-1 min-w-[140px]">Island Founder Jump (4.5× Barrier)</button>\n'
        "    </div>\n"
        '    <div class="md:col-span-5 space-y-1">\n'
        '      <div class="flex items-center justify-between text-xs">\n'
        '        <label for="wt2-sb1-dur" class="font-medium text-[var(--foreground)]">Focal Branch Duration</label>\n'
        '        <span id="wt2-sb1-dur-val" class="font-mono font-semibold tabular-nums text-[var(--primary)]">2.2 ky</span>\n'
        "      </div>\n"
        '      <input id="wt2-sb1-dur" type="range" min="0.5" max="4.0" step="0.1" value="2.2" aria-valuetext="2.2 thousand years" class="wt2-range" />\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="grid grid-cols-1 md:grid-cols-2 gap-3">\n'
        '    <div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-2.5 min-w-0">\n'
        '      <div class="text-xs font-semibold text-[var(--muted-foreground)] mb-1">A. Time-Calibrated Tree (ticks = sound laws)</div>\n'
        '      <div class="wt2-svg-scroll"><svg id="wt2-sb1-tree-svg" viewBox="0 0 360 225" class="wt2-svg-compact h-auto select-none" role="img" aria-label="Mini phylogeny comparing branch duration and sound-law accumulation on L03"></svg></div>\n'
        "    </div>\n"
        '    <div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-2.5 min-w-0">\n'
        '      <div class="text-xs font-semibold text-[var(--muted-foreground)] mb-1">B. 2D Bounded OU Habitat &amp; Contact Kernel</div>\n'
        '      <div class="wt2-svg-scroll"><svg id="wt2-sb1-map-svg" viewBox="0 0 360 225" class="wt2-svg-compact h-auto select-none" role="img" aria-label="2D Ornstein-Uhlenbeck habitat showing Mainland contact halo or Island barrier jump"></svg></div>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div id="wt2-sb1-kpis" class="grid grid-cols-2 lg:grid-cols-4 gap-2.5"></div>\n'
        '  <p id="wt2-sb1-caption" class="text-xs text-[var(--muted-foreground)] leading-relaxed"></p>\n'
        "</section>"
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Geography Shapes the Clock",
            (
                "Lineages branch along a birth–death tree while drifting across a 2D habitat. "
                "Jumping across a sea or mountain barrier isolates a daughter—slowing its sound-change clock and blocking areal waves, like Icelandic vs. Continental Scandinavian."
            ),
        )
        + sandbox_1
        + "</article>"
    )


def _ch3_four_tier_svg() -> str:
    """Render the Ch. 3 4-tier orthogonal WordForm diagram."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-2.5">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Four-tier orthogonal word graph for proto-form ka plus pa33 minus ti">\n'
        '    <svg viewBox="0 0 600 226" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Four orthogonal word tiers: SegSlot with boundaries, Morph ownership, ToneAuto Chao tone, and DerivedSyllable">\n'
        '      <text x="12" y="40" font-size="12.5" font-weight="700" fill="var(--chart-6)">Tier 4 · Syllables</text>\n'
        '      <text x="12" y="57" font-size="12" fill="var(--muted-foreground)">Dynamic onset/coda</text>\n'
        "\n"
        '      <text x="12" y="92" font-size="12.5" font-weight="700" fill="var(--chart-4)">Tier 3 · ToneAuto</text>\n'
        '      <text x="12" y="109" font-size="12" fill="var(--muted-foreground)">Autosegmental Chao</text>\n'
        "\n"
        '      <text x="12" y="144" font-size="12.5" font-weight="700" fill="var(--chart-2)">Tier 2 · Morph</text>\n'
        '      <text x="12" y="161" font-size="12" fill="var(--muted-foreground)">Slot ownership</text>\n'
        "\n"
        '      <text x="12" y="196" font-size="12.5" font-weight="700" fill="var(--foreground)">Tier 1 · SegSlot</text>\n'
        '      <text x="12" y="213" font-size="12" fill="var(--muted-foreground)">BIPA + boundaries</text>\n'
        "\n"
        '      <rect x="154" y="20" width="116" height="36" rx="6" fill="var(--content)" stroke="var(--chart-6)" stroke-width="1.5" />\n'
        '      <text x="212" y="42" text-anchor="middle" font-size="13" font-family="monospace" fill="var(--foreground)">σ₁ [k a]</text>\n'
        "\n"
        '      <rect x="302" y="20" width="124" height="36" rx="6" fill="var(--content)" stroke="var(--chart-6)" stroke-width="1.8" />\n'
        '      <text x="364" y="42" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--chart-6)">σ₂ [ˈp a <tspan class="chao-tone-svg" dy="-0.36em">33</tspan><tspan dy="0.27em">]</tspan></text>\n'
        "\n"
        '      <rect x="458" y="20" width="120" height="36" rx="6" fill="var(--content)" stroke="var(--chart-6)" stroke-width="1.5" />\n'
        '      <text x="518" y="42" text-anchor="middle" font-size="13" font-family="monospace" fill="var(--foreground)">σ₃ [t i]</text>\n'
        "\n"
        '      <rect x="353" y="72" width="84" height="32" rx="16" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.8" />\n'
        '      <text x="395" y="93" text-anchor="middle" font-size="13" font-weight="700" fill="var(--chart-4)">M (<tspan class="chao-tone-svg" dy="-0.36em">33</tspan><tspan dy="0.27em">)</tspan></text>\n'
        '      <path d="M 395 104 L 395 173" stroke="var(--chart-4)" stroke-width="2" stroke-dasharray="4 3" />\n'
        '      <circle cx="395" cy="175" r="3.5" fill="var(--chart-4)" />\n'
        '      <text x="446" y="93" font-size="12" fill="var(--muted-foreground)">Blocked by opaque +</text>\n'
        "\n"
        '      <rect x="154" y="124" width="116" height="32" rx="6" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.5" />\n'
        '      <text x="212" y="144" text-anchor="middle" font-size="12" font-weight="600" fill="var(--chart-4)">compound_stem</text>\n'
        "\n"
        '      <rect x="302" y="124" width="124" height="32" rx="6" fill="var(--content)" stroke="var(--chart-1)" stroke-width="1.5" />\n'
        '      <text x="364" y="144" text-anchor="middle" font-size="12.5" font-weight="600" fill="var(--chart-1)">root</text>\n'
        "\n"
        '      <rect x="458" y="124" width="120" height="32" rx="6" fill="var(--content)" stroke="var(--chart-3)" stroke-width="1.5" />\n'
        '      <text x="518" y="144" text-anchor="middle" font-size="12.5" font-weight="600" fill="var(--chart-3)">suffix</text>\n'
        "\n"
        '      <g font-family="monospace" font-size="14" font-weight="700" text-anchor="middle">\n'
        '        <rect x="158" y="176" width="46" height="34" rx="5" fill="var(--content)" stroke="var(--border)" /><text x="181" y="198" fill="var(--foreground)">k</text>\n'
        '        <rect x="218" y="176" width="46" height="34" rx="5" fill="var(--content)" stroke="var(--border)" /><text x="241" y="198" fill="var(--foreground)">a</text>\n'
        '        <circle cx="286" cy="193" r="12" fill="var(--secondary)" stroke="var(--warning)" stroke-width="1.5" /><text x="286" y="198" fill="var(--warning)">+</text>\n'
        '        <rect x="308" y="176" width="46" height="34" rx="5" fill="var(--content)" stroke="var(--border)" /><text x="331" y="198" fill="var(--foreground)">p</text>\n'
        '        <rect x="372" y="176" width="46" height="34" rx="5" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.6" /><text x="395" y="198" fill="var(--foreground)">a</text>\n'
        '        <circle cx="442" cy="193" r="12" fill="var(--secondary)" stroke="var(--chart-2)" stroke-width="1.5" /><text x="442" y="198" fill="var(--chart-2)">-</text>\n'
        '        <rect x="464" y="176" width="46" height="34" rx="5" fill="var(--content)" stroke="var(--border)" /><text x="487" y="198" fill="var(--foreground)">t</text>\n'
        '        <rect x="526" y="176" width="46" height="34" rx="5" fill="var(--content)" stroke="var(--border)" /><text x="549" y="198" fill="var(--foreground)">i</text>\n'
        "      </g>\n"
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Four orthogonal tiers.</strong> '
        'Opaque <code class="font-mono">+</code> blocks resyllabification and tone spread until fusion, while <code class="font-mono">-</code> lets lenition pass.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch3_tone_ctmc_svg() -> str:
    """Render the Ch. 3 Unified 3-State Tone/Prosody CTMC with zero arc-over-text crossings."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-2.5">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Unified 3-state tone and prosody continuous-time Markov chain">\n'
        '    <svg viewBox="0 0 600 264" class="wt2-svg-wide h-auto select-none" role="img" aria-label="3-state CTMC between Atonal, Simple, and Complex tone systems with tonogenesis gains and tonoexodus losses">\n'
        "      <defs>\n"
        '        <marker id="wt2-t-fwd" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-4)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-t-rev" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-6)" />\n'
        "        </marker>\n"
        "      </defs>\n"
        '      <!-- Top gain arcs (wide vertical clearance around labels) -->\n'
        '      <text x="300" y="16" text-anchor="middle" font-size="12" font-weight="600" fill="var(--chart-4)">Coda-loss tonogenesis · 0.036/ky</text>\n'
        '      <path d="M 84 98 C 100 6, 500 6, 516 98" fill="none" stroke="var(--chart-4)" stroke-width="1.8" marker-end="url(#wt2-t-fwd)" />\n'
        '      <text x="192" y="72" text-anchor="middle" font-size="12" fill="var(--chart-4)">Registrogenesis</text>\n'
        '      <path d="M 148 108 Q 192 78 236 108" fill="none" stroke="var(--chart-4)" stroke-width="1.6" marker-end="url(#wt2-t-fwd)" />\n'
        '      <text x="408" y="72" text-anchor="middle" font-size="12" fill="var(--chart-4)">2° split · 0.075/ky</text>\n'
        '      <path d="M 364 108 Q 408 78 452 108" fill="none" stroke="var(--chart-4)" stroke-width="1.6" marker-end="url(#wt2-t-fwd)" />\n'
        "\n"
        '      <!-- 3 State Nodes -->\n'
        '      <rect x="16" y="102" width="136" height="54" rx="8" fill="var(--content)" stroke="var(--border)" stroke-width="1.8" />\n'
        '      <text x="84" y="125" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--foreground)">S0 · Atonal</text>\n'
        '      <text x="84" y="144" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">58.3% WALS 13A</text>\n'
        "\n"
        '      <rect x="232" y="102" width="136" height="54" rx="8" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.8" />\n'
        '      <text x="300" y="125" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--chart-4)">S1 · Simple</text>\n'
        '      <text x="300" y="144" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">25.0% · H/L &amp; sandhi</text>\n'
        "\n"
        '      <rect x="448" y="102" width="136" height="54" rx="8" fill="var(--content)" stroke="var(--chart-4)" stroke-width="2" />\n'
        '      <text x="516" y="125" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--chart-4)">S2 · Complex</text>\n'
        '      <text x="516" y="144" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">16.7% · 3–6 Chao</text>\n'
        "\n"
        '      <!-- Bottom loss arcs (cleanly separated from labels) -->\n'
        '      <path d="M 236 154 Q 192 178 148 154" fill="none" stroke="var(--chart-6)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#wt2-t-rev)" />\n'
        '      <path d="M 452 154 Q 408 178 364 154" fill="none" stroke="var(--chart-6)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#wt2-t-rev)" />\n'
        '      <text x="192" y="192" text-anchor="middle" font-size="12" fill="var(--chart-6)">Tonoexodus → stress</text>\n'
        '      <text x="408" y="192" text-anchor="middle" font-size="12" fill="var(--chart-6)">Merger (0.095/ky)</text>\n'
        '      <path d="M 516 158 C 500 248, 100 248, 84 158" fill="none" stroke="var(--chart-6)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#wt2-t-rev)" />\n'
        '      <text x="300" y="250" text-anchor="middle" font-size="12" fill="var(--chart-6)">Direct tone collapse → stress reanalysis (0.005/ky)</text>\n'
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Stationary bidirectional cycle.</strong> '
        'Preconditions trigger coda or onset tonogenesis, while mergers and <em>tonoexodus</em> prevent runaway saturation.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch3_html() -> str:
    ch = PART2_CHAPTERS[2]
    sandbox_2 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb2-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Sandbox 2</div>\n'
        '      <h3 id="wt2-sb2-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">Chronological Divergent Branch Stepper</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Step a proto-word down two diverging sister branches and inspect all four tiers.</p>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="flex flex-wrap gap-2" role="group" aria-label="Etymon trajectory preset">\n'
        '    <button type="button" id="wt2-sb2-preset-a" data-sb2-preset="tonogenesis" aria-pressed="true" class="wt2-seg-btn wt2-seg-active flex-1 min-w-[180px]">1. Coda-Loss Tonogenesis &amp; Palatalization</button>\n'
        '    <button type="button" id="wt2-sb2-preset-b" data-sb2-preset="fusion" aria-pressed="false" class="wt2-seg-btn flex-1 min-w-[180px]">2. Boundary Fusion, Lenition &amp; Tone Redocking</button>\n'
        "  </div>\n"
        '  <div class="flex flex-wrap items-center justify-between gap-2 pt-1">\n'
        '    <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Time step checkpoints">\n'
        '      <button type="button" data-sb2-step="0" aria-pressed="true" class="wt2-step-pill wt2-step-active">0.0 ky</button>\n'
        '      <button type="button" data-sb2-step="1" aria-pressed="false" class="wt2-step-pill">0.7 ky</button>\n'
        '      <button type="button" data-sb2-step="2" aria-pressed="false" class="wt2-step-pill">1.6 ky</button>\n'
        '      <button type="button" data-sb2-step="3" aria-pressed="false" class="wt2-step-pill">2.6 ky</button>\n'
        "    </div>\n"
        '    <div class="flex items-center gap-1.5">\n'
        '      <button type="button" id="wt2-sb2-prev" class="wt2-btn-secondary">← Prev</button>\n'
        '      <button type="button" id="wt2-sb2-next" class="wt2-btn-primary">Next →</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div id="wt2-sb2-stage" class="grid grid-cols-1 md:grid-cols-2 gap-3"></div>\n'
        '  <div id="wt2-sb2-note" class="text-xs text-[var(--muted-foreground)] bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3 leading-relaxed"></div>\n'
        "</section>"
    )

    hood = _under_the_hood(
        "45/55 Cascades, Wedel Merger Damping &amp; 4-Pass Tone Sandhi",
        (
            ("Natural Cascades", "45% natural-class · 55% segment · 22% push-chain", "Preserves feature alignment across daughter branches"),
            ("Anti-Pathology", "exp(−wedel_k·2.2·FL) &amp; UP-tail deletion", "Blocks homophony collapse; clamps 10C/3V–65 segs"),
            ("Tone &amp; Areal", "4-pass OCP/sandhi + REDOCK + ≤0.6 ky waves", "Rescues stranded tones; injects Sprachbund waves"),
        ),
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "How Forms Evolve",
            (
                "Words evolve as 4-tier structures—segments, morpheme boundaries, syllables, and tones—rather than flat strings. "
                "Branches sample natural-class shifts, chain shifts, and length-biased erosion while keeping inventories realistic. "
                "A bidirectional 3-state cycle governs tonogenesis and <em>tonoexodus</em>."
            ),
        )
        + _ch3_four_tier_svg()
        + _ch3_tone_ctmc_svg()
        + sandbox_2
        + hood
        + "</article>"
    )


def _ch4_pool_conveyor_svg() -> str:
    """Render the Ch. 4 2-lane co-evolving latent pool conveyor SVG."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-2.5">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Two-lane co-evolving latent vocabulary pool conveyor diagram">\n'
        '    <svg viewBox="0 0 600 232" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Both Core Lane and 3x Latent Pool evolve under the same branch laws before CLICS3 semantic shift promotes pool word qaro into CONCEPT_014">\n'
        "      <defs>\n"
        '        <marker id="wt2-pool-arr" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--muted-foreground)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-pool-c2" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-2)" />\n'
        "        </marker>\n"
        "      </defs>\n"
        "\n"
        '      <!-- Shared branch law header -->\n'
        '      <rect x="12" y="8" width="576" height="28" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="300" y="26" text-anchor="middle" font-size="12" font-weight="700" fill="var(--foreground)">Same Branch Laws Applied to Both Lanes:   *p &gt; f / V_V   ·   *k &gt; ʔ   ·   *l &gt; r</text>\n'
        "\n"
        '      <!-- Lane 1: Core Lane -->\n'
        '      <rect x="12" y="52" width="126" height="48" rx="6" fill="var(--content)" stroke="var(--warning)" stroke-width="1.4" />\n'
        '      <text x="22" y="72" font-size="12.5" font-weight="700" fill="var(--warning)">Core Lane</text>\n'
        '      <text x="22" y="90" font-size="12" font-family="monospace" fill="var(--muted-foreground)">CONCEPT_014</text>\n'
        "\n"
        '      <rect x="154" y="53" width="96" height="46" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="202" y="73" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--foreground)">*a p i</text>\n'
        '      <text x="202" y="90" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">t = 0.0 ky</text>\n'
        '      <line x1="250" y1="76" x2="272" y2="76" stroke="var(--muted-foreground)" stroke-width="1.6" marker-end="url(#wt2-pool-arr)" />\n'
        "\n"
        '      <rect x="278" y="53" width="96" height="46" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="326" y="73" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--foreground)">*a f i</text>\n'
        '      <text x="326" y="90" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">*p &gt; f</text>\n'
        '      <line x1="374" y1="76" x2="396" y2="76" stroke="var(--muted-foreground)" stroke-width="1.6" marker-end="url(#wt2-pool-arr)" />\n'
        "\n"
        '      <rect x="402" y="53" width="80" height="46" rx="6" fill="var(--content)" stroke="var(--error)" stroke-width="1.4" stroke-dasharray="4 3" />\n'
        '      <text x="442" y="73" text-anchor="middle" font-size="12.5" font-family="monospace" fill="var(--error)">✗ *a f i</text>\n'
        '      <text x="442" y="90" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">retired</text>\n'
        "\n"
        '      <rect x="496" y="53" width="92" height="46" rx="6" fill="var(--accent)" stroke="var(--chart-2)" stroke-width="2" />\n'
        '      <text x="542" y="73" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--chart-2)">ʔ a r o</text>\n'
        '      <text x="542" y="90" text-anchor="middle" font-size="12" font-weight="600" fill="var(--chart-2)">✓ native</text>\n'
        "\n"
        '      <!-- Lane 2: 3x Latent Pool -->\n'
        '      <rect x="12" y="124" width="126" height="48" rx="6" fill="var(--content)" stroke="var(--chart-2)" stroke-width="1.5" />\n'
        '      <text x="22" y="144" font-size="12.5" font-weight="700" fill="var(--chart-2)">3× Latent Pool</text>\n'
        '      <text x="22" y="162" font-size="12" font-family="monospace" fill="var(--muted-foreground)">POOL_0089</text>\n'
        "\n"
        '      <rect x="154" y="125" width="96" height="46" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="202" y="145" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--foreground)">*k a l o</text>\n'
        '      <text x="202" y="162" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">t = 0.0 ky</text>\n'
        '      <line x1="250" y1="148" x2="272" y2="148" stroke="var(--muted-foreground)" stroke-width="1.6" marker-end="url(#wt2-pool-arr)" />\n'
        "\n"
        '      <rect x="278" y="125" width="96" height="46" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="326" y="145" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--foreground)">*ʔ a l o</text>\n'
        '      <text x="326" y="162" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">*k &gt; ʔ</text>\n'
        '      <line x1="374" y1="148" x2="396" y2="148" stroke="var(--muted-foreground)" stroke-width="1.6" marker-end="url(#wt2-pool-arr)" />\n'
        "\n"
        '      <rect x="402" y="125" width="94" height="46" rx="6" fill="var(--content)" stroke="var(--chart-2)" stroke-width="1.8" />\n'
        '      <text x="449" y="145" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--chart-2)">ʔ a r o</text>\n'
        '      <text x="449" y="162" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">*l &gt; r</text>\n'
        "\n"
        '      <!-- Promotion curve up into Core Lane -->\n'
        '      <path d="M 496 148 Q 542 148 542 104" fill="none" stroke="var(--chart-2)" stroke-width="2.2" marker-end="url(#wt2-pool-c2)" />\n'
        '      <text x="546" y="168" text-anchor="middle" font-size="12" font-weight="700" fill="var(--chart-2)">CLICS³ shift</text>\n'
        "\n"
        '      <!-- Summary strip -->\n'
        '      <rect x="12" y="190" width="576" height="30" rx="6" fill="var(--accent)" stroke="var(--chart-2)" stroke-width="1.2" />\n'
        '      <text x="300" y="209" text-anchor="middle" font-size="12" font-weight="600" fill="var(--foreground)">Result: 100% native phonology (*k &gt; ʔ, *l &gt; r already ran) — never random noise</text>\n'
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Co-evolving 3× pool.</strong> '
        'Latent words undergo every branch law first, so replacements obey native historical phonology.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch4_paradigm_matrix_svg() -> str:
    """Render the Ch. 4 3-stage variable-cell paradigm evolution mini-matrix SVG."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-2.5">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Three-stage dynamic paradigm evolution: agglutinative gain, fusion with metaphony, and analogical leveling">\n'
        '    <svg viewBox="0 0 600 186" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Variable-cell paradigm progressing from agglutinative affix gain to boundary fusion and metaphony, then analogical leveling and cell retirement">\n'
        "      <defs>\n"
        '        <marker id="wt2-mat-arr" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--primary)" />\n'
        "        </marker>\n"
        "      </defs>\n"
        "\n"
        '      <!-- Stage 1 -->\n'
        '      <rect x="12" y="10" width="174" height="166" rx="8" fill="var(--content)" stroke="var(--chart-3)" stroke-width="1.6" />\n'
        '      <text x="99" y="31" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--chart-3)">1. Agglutinative Gain</text>\n'
        '      <rect x="20" y="44" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--card-border)" />\n'
        '      <text x="27" y="62" font-size="12" font-weight="600" fill="var(--muted-foreground)">NOM</text>\n'
        '      <text x="63" y="62" font-size="12" font-family="monospace" font-weight="700" fill="var(--foreground)">pat</text>\n'
        '      <rect x="20" y="76" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--card-border)" />\n'
        '      <text x="27" y="94" font-size="12" font-weight="600" fill="var(--muted-foreground)">GEN</text>\n'
        '      <text x="63" y="94" font-size="12" font-family="monospace" font-weight="700" fill="var(--foreground)">pat-ka</text>\n'
        '      <rect x="20" y="108" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--success)" stroke-width="1.4" />\n'
        '      <text x="27" y="126" font-size="12" font-weight="600" fill="var(--success)">LOC</text>\n'
        '      <text x="63" y="126" font-size="12" font-family="monospace" font-weight="700" fill="var(--success)">pat-na (+new)</text>\n'
        '      <text x="99" y="160" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">65% grammaticalized</text>\n'
        "\n"
        '      <line x1="188" y1="92" x2="210" y2="92" stroke="var(--primary)" stroke-width="2" marker-end="url(#wt2-mat-arr)" />\n'
        "\n"
        '      <!-- Stage 2 -->\n'
        '      <rect x="213" y="10" width="174" height="166" rx="8" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.6" />\n'
        '      <text x="300" y="31" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--chart-4)">2. Fusion + Metaphony</text>\n'
        '      <rect x="221" y="44" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--card-border)" />\n'
        '      <text x="228" y="62" font-size="12" font-weight="600" fill="var(--muted-foreground)">NOM</text>\n'
        '      <text x="264" y="62" font-size="12" font-family="monospace" font-weight="700" fill="var(--foreground)">pat</text>\n'
        '      <rect x="221" y="76" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--chart-4)" stroke-width="1.4" />\n'
        '      <text x="228" y="94" font-size="12" font-weight="600" fill="var(--chart-4)">GEN</text>\n'
        '      <text x="264" y="94" font-size="12" font-family="monospace" font-weight="700" fill="var(--chart-4)">pet-k (umlaut)</text>\n'
        '      <rect x="221" y="108" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--card-border)" />\n'
        '      <text x="228" y="126" font-size="12" font-weight="600" fill="var(--muted-foreground)">LOC</text>\n'
        '      <text x="264" y="126" font-size="12" font-family="monospace" font-weight="700" fill="var(--foreground)">pat-n</text>\n'
        '      <text x="300" y="160" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">High I-complexity</text>\n'
        "\n"
        '      <line x1="389" y1="92" x2="411" y2="92" stroke="var(--primary)" stroke-width="2" marker-end="url(#wt2-mat-arr)" />\n'
        "\n"
        '      <!-- Stage 3 -->\n'
        '      <rect x="414" y="10" width="174" height="166" rx="8" fill="var(--content)" stroke="var(--chart-2)" stroke-width="1.6" />\n'
        '      <text x="501" y="31" text-anchor="middle" font-size="12.5" font-weight="700" fill="var(--chart-2)">3. Analogical Leveling</text>\n'
        '      <rect x="422" y="44" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--card-border)" />\n'
        '      <text x="429" y="62" font-size="12" font-weight="600" fill="var(--muted-foreground)">NOM</text>\n'
        '      <text x="465" y="62" font-size="12" font-family="monospace" font-weight="700" fill="var(--foreground)">pat</text>\n'
        '      <rect x="422" y="76" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--chart-2)" stroke-width="1.4" />\n'
        '      <text x="429" y="94" font-size="12" font-weight="600" fill="var(--chart-2)">GEN</text>\n'
        '      <text x="465" y="94" font-size="12" font-family="monospace" font-weight="700" fill="var(--chart-2)">pat-k (level)</text>\n'
        '      <rect x="422" y="108" width="158" height="28" rx="4" fill="var(--card)" stroke="var(--border)" stroke-dasharray="3 2" />\n'
        '      <text x="429" y="126" font-size="12" font-weight="600" fill="var(--muted-foreground)">LOC</text>\n'
        '      <text x="465" y="126" font-size="12" font-family="monospace" fill="var(--muted-foreground)">(retired)</text>\n'
        '      <text x="501" y="160" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">E–I balanced</text>\n'
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Variable-cell paradigms.</strong> '
        'E–I complexity coupling balances new grammaticalized affixes against fusion and analogical leveling.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch4_html() -> str:
    ch = PART2_CHAPTERS[3]
    sandbox_3 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb3-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Sandbox 3</div>\n'
        '      <h3 id="wt2-sb3-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">Early Loan vs. Late Loan Time-Machine</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Scrub borrowing time <code class="font-mono">t_loan</code> before or after recipient sound laws (<code class="font-mono">1.6 ky</code>, <code class="font-mono">2.2 ky</code>).</p>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">\n'
        '    <div class="md:col-span-7 space-y-1">\n'
        '      <div class="flex items-center justify-between text-xs">\n'
        '        <label for="wt2-sb3-time" class="font-medium text-[var(--foreground)]">Borrowing Timestamp <code class="font-mono">t_loan</code></label>\n'
        '        <span id="wt2-sb3-time-val" class="font-mono font-semibold tabular-nums text-[var(--primary)]">0.9 ky</span>\n'
        "      </div>\n"
        '      <input id="wt2-sb3-time" type="range" min="0.4" max="3.1" step="0.1" value="0.9" aria-valuetext="0.9 thousand years" class="wt2-range" />\n'
        "    </div>\n"
        '    <div class="md:col-span-5 flex flex-wrap gap-2">\n'
        '      <button type="button" id="wt2-sb3-early" data-sb3-jump="0.9" class="wt2-seg-btn wt2-seg-active flex-1">Early Loan (0.9 ky)</button>\n'
        '      <button type="button" id="wt2-sb3-late" data-sb3-jump="2.5" class="wt2-seg-btn flex-1">Late Loan (2.5 ky)</button>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div class="wt2-svg-scroll bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-2.5" role="region" tabindex="0" aria-label="Borrowing stratum timeline relative to sound change gates">\n'
        '    <svg id="wt2-sb3-svg" viewBox="0 0 580 166" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Timeline showing early pre-shift vs late post-shift loan outcomes"></svg>\n'
        "  </div>\n"
        '  <div id="wt2-sb3-cards" class="grid grid-cols-1 sm:grid-cols-3 gap-2.5"></div>\n'
        '  <div id="wt2-sb3-meta" class="text-xs text-[var(--muted-foreground)] bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3 leading-relaxed"></div>\n'
        "</section>"
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Morphology, Turnover & Contact",
            (
                "Inflectional paradigms gain, fuse, and level cells over time, while meanings shift and neighbors exchange loanwords. "
                "Replacement words draw from a <strong>co-evolving 3× latent pool</strong> so their phonology stays 100% native. "
                "Loans stratify cleanly by arrival time."
            ),
        )
        + _ch4_pool_conveyor_svg()
        + _ch4_paradigm_matrix_svg()
        + sandbox_3
        + "</article>"
    )


def _ch5_firewall_svg() -> str:
    """Render the Ch. 5 Blind CLDF vs Internal-Node Truth firewall schematic."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-2.5">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Strict firewall between Blind CLDF Export and Ground-Truth Sidecars">\n'
        '    <svg viewBox="0 0 600 178" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Firewall separating blind leaf-only CLDF wordlist from internal-node truth and Oracle sidecars">\n'
        '      <rect x="14" y="16" width="256" height="148" rx="8" fill="var(--content)" stroke="var(--chart-2)" stroke-width="1.8" />\n'
        '      <text x="28" y="39" font-size="13.5" font-weight="700" fill="var(--chart-2)">BLIND CLDF (Solver Sees)</text>\n'
        '      <text x="28" y="61" font-size="12.5" fill="var(--foreground)">• Leaf forms only (L01..L12)</text>\n'
        '      <text x="28" y="82" font-size="12.5" fill="var(--foreground)">• Lat/Lon, ISO, Glottocode stripped</text>\n'
        '      <text x="28" y="103" font-size="12.5" fill="var(--foreground)">• Opaque CONCEPT_NNN &amp; F_*</text>\n'
        '      <text x="28" y="124" font-size="12.5" fill="var(--foreground)">• SHA-256 shuffled COG_0001..</text>\n'
        '      <text x="28" y="145" font-size="12.5" fill="var(--foreground)">• T01 time tree (no rate leaks)</text>\n'
        "\n"
        '      <line x1="300" y1="12" x2="300" y2="166" stroke="var(--error)" stroke-width="2.5" stroke-dasharray="6 4" />\n'
        '      <rect x="275" y="72" width="50" height="28" rx="4" fill="var(--card)" stroke="var(--error)" stroke-width="1.4" />\n'
        '      <text x="300" y="90" text-anchor="middle" font-size="12" font-weight="700" fill="var(--error)">AUDIT</text>\n'
        "\n"
        '      <rect x="330" y="16" width="256" height="148" rx="8" fill="var(--content)" stroke="var(--primary)" stroke-width="1.8" />\n'
        '      <text x="344" y="39" font-size="13.5" font-weight="700" fill="var(--primary)">TRUTH + ORACLE (Evaluation)</text>\n'
        '      <text x="344" y="61" font-size="12.5" fill="var(--foreground)">• truth/proto_lexicons.json</text>\n'
        '      <text x="344" y="82" font-size="12.5" fill="var(--foreground)">• truth/branch_rules &amp; traces</text>\n'
        '      <text x="344" y="103" font-size="12.5" fill="var(--foreground)">• Loan donor &amp; timestamp logs</text>\n'
        '      <text x="344" y="124" font-size="12.5" fill="var(--foreground)">• Level 0 / I / II Oracle bounds</text>\n'
        '      <text x="344" y="145" font-size="12.5" fill="var(--foreground)">• validate_bundle() leakage check</text>\n'
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Zero metadata leakage.</strong> '
        'Exported CLDF omits geography, glosses, rates, and loan flags while <code class="font-mono">validate_bundle()</code> audits every file.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch5_html() -> str:
    ch = PART2_CHAPTERS[4]
    sandbox_4 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb4-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Sandbox 4</div>\n'
        '      <h3 id="wt2-sb4-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">The 4 Identifiability Ceilings</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Pick a regime to see what comparative evidence recovers and where exact bounds cap accuracy.</p>\n'
        "    </div>\n"
        "  </div>\n"
        '  <div id="wt2-sb4-tablist" role="tablist" aria-label="Identifiability ceiling cases" class="wt2-tablist border-b border-[var(--border)] gap-1">\n'
        '    <button type="button" role="tab" id="wt2-sb4-tab-0" data-sb4-tab="0" aria-selected="true" class="wt2-tab-btn">1. Strictly Identifiable</button>\n'
        '    <button type="button" role="tab" id="wt2-sb4-tab-1" data-sb4-tab="1" aria-selected="false" class="wt2-tab-btn">2. Up to Relabelling</button>\n'
        '    <button type="button" role="tab" id="wt2-sb4-tab-2" data-sb4-tab="2" aria-selected="false" class="wt2-tab-btn">3. Root Cladistic Tie</button>\n'
        '    <button type="button" role="tab" id="wt2-sb4-tab-3" data-sb4-tab="3" aria-selected="false" class="wt2-tab-btn">4. Pan-Family Merger</button>\n'
        "  </div>\n"
        '  <div id="wt2-sb4-panel" role="tabpanel" aria-labelledby="wt2-sb4-tab-0" tabindex="0" class="grid grid-cols-1 md:grid-cols-12 gap-3 items-start">\n'
        '    <div class="md:col-span-6 bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-2.5 min-w-0">\n'
        '      <div class="wt2-svg-scroll"><svg id="wt2-sb4-svg" viewBox="0 0 360 172" class="wt2-svg-compact h-auto select-none" role="img" aria-label="Toy tree illustrating exact identifiability fiber for the selected scenario"></svg></div>\n'
        "    </div>\n"
        '    <div id="wt2-sb4-detail" class="md:col-span-6 space-y-2.5"></div>\n'
        "  </div>\n"
        "</section>"
    )

    hood = _under_the_hood(
        "Track C Micro-Noise &amp; 3-Level Oracle Architecture",
        (
            ("Track C Noise", "2.5% light_default (8.0% fieldwork_noisy)", "Lexical exceptions (1.2%), metathesis, Miller–Nicely slips"),
            ("Level 0 &amp; I", "Fitch etymon ties + Counterfactual F_reg replay", "Separates pan-clade mergers from bijective relabellings"),
            ("Level II &amp; Cells", "MSA, Sankoff, CTMC + Oblique fiber intersection", "Breaks citation-only devoicing ties via oblique forms"),
        ),
    )

    cta_card = (
        '<div class="wt2-cta-card wt2-reveal p-5 sm:p-6 space-y-4">\n'
        '  <div class="space-y-1.5">\n'
        '    <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Family Verification</div>\n'
        '    <h3 class="text-lg sm:text-xl font-bold text-[var(--foreground)]">Inspect Real Generated Worlds End-to-End</h3>\n'
        '    <p class="text-sm text-[var(--muted-foreground)] max-w-2xl leading-relaxed">Scrub 8 generated language families across time, inspect 4-tier word derivations, and audit the Exact Identifiability Oracle.</p>\n'
        "  </div>\n"
        '  <div class="flex flex-wrap items-center gap-3">\n'
        '    <button type="button" data-wt-nav="inspector" class="wt2-btn-primary wt2-cta-btn">Explore 8 Generated Language Families Live →</button>\n'
        '    <button type="button" data-wt-nav="part-1" class="wt2-btn-secondary wt2-cta-btn">← Part I: Unsupervised LLM Harness</button>\n'
        "  </div>\n"
        "</div>"
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Fair Ceilings",
            (
                "A small touch of perceptual fieldwork noise (2.5%) hits the tips before exporting a strictly blind leaf wordlist. "
                "Because history itself erases some contrasts, our <strong>Exact Identifiability Oracle</strong> separates true model errors from irrecoverable loss."
            ),
        )
        + _ch5_firewall_svg()
        + sandbox_4
        + hood
        + cta_card
        + "</article>"
    )


def render_part2_html() -> str:
    """Render the complete 5-chapter Part II walkthrough body HTML."""
    chapters_html = "\n\n".join(
        [
            _ch1_html(),
            _ch2_html(),
            _ch3_html(),
            _ch4_html(),
            _ch5_html(),
        ]
    )
    return (
        '<div id="wt2-root" class="wt2-root space-y-10 sm:space-y-14">\n'
        f"{chapters_html}\n"
        "</div>"
    )


def render_part2_css() -> str:
    """Return scoped pure CSS (no <style> wrapper) strictly using semantic theme tokens."""
    return r"""
#wt2-root {
  color: var(--foreground);
  overflow-wrap: break-word;
}

#wt2-root h2,
#wt2-root h3 {
  text-wrap: balance;
}

#wt2-root p {
  text-wrap: pretty;
}

#wt2-root .wt2-pill {
  display: inline-flex;
  align-items: center;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.3;
  border: 1px solid var(--border);
}

#wt2-root .wt2-pill-primary {
  background: color-mix(in srgb, var(--primary) 14%, var(--card));
  border-color: color-mix(in srgb, var(--primary) 45%, var(--border));
  color: var(--primary);
}

#wt2-root .wt2-pill-muted {
  background: var(--secondary);
  color: var(--secondary-foreground);
}

#wt2-root .wt2-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 0.75rem;
}

#wt2-root .wt2-sandbox {
  background: var(--card);
  border: 1px solid color-mix(in srgb, var(--primary) 35%, var(--border));
  border-radius: 0.85rem;
}

#wt2-root .wt2-cta-card {
  background: color-mix(in srgb, var(--primary) 8%, var(--card));
  border: 1px solid color-mix(in srgb, var(--primary) 40%, var(--border));
  border-radius: 0.85rem;
}

#wt2-root .wt2-svg-scroll {
  overflow-x: auto;
  overscroll-behavior-x: contain;
  -webkit-overflow-scrolling: touch;
  max-inline-size: 100%;
}

#wt2-root .wt2-svg-wide {
  min-width: 0;
  width: 100%;
}

#wt2-root .wt2-svg-compact {
  min-width: 0;
  width: 100%;
}

/* Native <details> Key-Formula Accordions (no headings inside <summary>) */
#wt2-root .wt2-hood {
  background: var(--content);
  border: 1px solid var(--card-border);
  border-radius: 0.65rem;
  overflow: hidden;
}

#wt2-root .wt2-hood-summary {
  list-style: none;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem;
  padding: 0.75rem 0.9rem;
  cursor: pointer;
  font-size: 0.8125rem;
  font-weight: 600;
  color: var(--foreground);
  touch-action: manipulation;
  user-select: none;
}

#wt2-root .wt2-hood-summary::-webkit-details-marker {
  display: none;
}

#wt2-root .wt2-hood-summary::before {
  content: "";
  inline-size: 0.75em;
  block-size: 0.75em;
  flex-shrink: 0;
  background-color: var(--primary);
  clip-path: polygon(22% 14%, 86% 50%, 22% 86%);
  transform: rotate(0deg);
}

#wt2-root .wt2-hood-summary::after {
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

#wt2-root .wt2-hood[open] > .wt2-hood-summary::after {
  content: "Collapse";
}

#wt2-root .wt2-hood[open] > .wt2-hood-summary::before {
  transform: rotate(90deg);
}

#wt2-root .wt2-hood-summary:hover {
  background: var(--accent);
}

#wt2-root .wt2-hood-summary:focus-visible {
  outline: 2px solid var(--primary);
  outline-offset: -2px;
}

#wt2-root .wt2-hood-tag {
  display: inline-flex;
  align-items: center;
  padding: 0.12rem 0.45rem;
  border-radius: 0.35rem;
  font-size: 12px;
  font-weight: 700;
  background: color-mix(in srgb, var(--primary) 15%, var(--card));
  color: var(--primary);
  border: 1px solid color-mix(in srgb, var(--primary) 35%, var(--border));
}

#wt2-root .wt2-hood-body {
  padding: 0.75rem 0.95rem 0.9rem;
  border-top: 1px solid var(--card-border);
}

@media (prefers-reduced-motion: no-preference) {
  #wt2-root .wt2-hood-summary::before {
    transition: transform 0.2s ease;
  }
}

/* Buttons, Segmented Controls, Step Pills & Tabs */
#wt2-root button {
  touch-action: manipulation;
}

#wt2-root .wt2-seg-btn,
#wt2-root .wt2-step-pill,
#wt2-root .wt2-btn-primary,
#wt2-root .wt2-btn-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.35rem;
  padding: 0.48rem 0.85rem;
  border-radius: 0.5rem;
  font-size: 12.5px;
  font-weight: 600;
  border: 1px solid var(--border);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
  cursor: pointer;
  transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease, box-shadow 0.12s ease, transform 0.12s ease;
}

#wt2-root .wt2-seg-btn,
#wt2-root .wt2-step-pill,
#wt2-root .wt2-btn-secondary {
  background: var(--card);
  color: var(--foreground);
}

#wt2-root .wt2-seg-btn:hover:not(:disabled),
#wt2-root .wt2-step-pill:hover:not(:disabled),
#wt2-root .wt2-btn-secondary:hover:not(:disabled) {
  background: var(--accent);
  border-color: var(--primary);
  color: var(--primary);
}

#wt2-root .wt2-seg-btn.wt2-seg-active,
#wt2-root .wt2-step-pill.wt2-step-active,
#wt2-root .wt2-btn-primary {
  background: var(--primary);
  border-color: var(--primary);
  color: var(--primary-foreground);
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.16);
}

#wt2-root .wt2-btn-primary:hover:not(:disabled) {
  opacity: 0.92;
}
@media (prefers-reduced-motion: no-preference) {
  #wt2-root .wt2-seg-btn:hover:not(:disabled),
  #wt2-root .wt2-step-pill:hover:not(:disabled),
  #wt2-root .wt2-btn-secondary:hover:not(:disabled),
  #wt2-root .wt2-btn-primary:hover:not(:disabled),
  #wt2-root .wt2-tab-btn:hover {
    transform: translateY(-1px);
  }
}

#wt2-root button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

#wt2-root .wt2-cta-btn {
  padding: 0.6rem 1.05rem;
  font-size: 13px;
}

#wt2-root button:focus-visible,
#wt2-root [tabindex="0"]:focus-visible {
  outline: 2px solid var(--primary);
  outline-offset: 2px;
}

/* Single-Row Scrollable Tablist (Sandbox 4) */
#wt2-root .wt2-tablist {
  display: flex;
  flex-wrap: nowrap;
  gap: 0.35rem;
  padding-bottom: 0.5rem;
  overflow-x: auto;
  overscroll-behavior-x: contain;
  scroll-snap-type: inline proximity;
  -webkit-overflow-scrolling: touch;
  scrollbar-width: none;
}

#wt2-root .wt2-tablist::-webkit-scrollbar {
  display: none;
}

#wt2-root .wt2-tab-btn {
  position: relative;
  flex: none;
  scroll-snap-align: start;
  white-space: nowrap;
  padding: 0.48rem 0.85rem;
  border-radius: 0.5rem;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--foreground);
  background: var(--content);
  border: 1px solid var(--border);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
  cursor: pointer;
  transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease, transform 0.12s ease;
}

#wt2-root .wt2-tab-btn:hover {
  color: var(--primary);
  background: var(--accent);
  border-color: var(--primary);
}

#wt2-root .wt2-tab-btn[aria-selected="true"] {
  color: var(--primary-foreground);
  background: var(--primary);
  border-color: var(--primary);
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.16);
}

/* Native Range Sliders */
#wt2-root .wt2-range {
  --wt2-pct: 50%;
  appearance: none;
  -webkit-appearance: none;
  inline-size: 100%;
  block-size: 2.25rem;
  margin: 0;
  padding: 0;
  border: 0;
  background: transparent;
  cursor: pointer;
  touch-action: manipulation;
}

#wt2-root .wt2-range::-webkit-slider-runnable-track {
  block-size: 0.45rem;
  border-radius: 999px;
  background: linear-gradient(
    to right,
    var(--primary) var(--wt2-pct),
    var(--border) var(--wt2-pct)
  );
}

#wt2-root .wt2-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  inline-size: 1.25rem;
  block-size: 1.25rem;
  margin-block-start: -0.4rem;
  border-radius: 50%;
  border: 2px solid var(--card);
  background: var(--primary);
}

#wt2-root .wt2-range::-moz-range-track {
  block-size: 0.45rem;
  border-radius: 999px;
  border: 0;
  background: var(--border);
}

#wt2-root .wt2-range::-moz-range-progress {
  block-size: 0.45rem;
  border-radius: 999px;
  background: var(--primary);
}

#wt2-root .wt2-range::-moz-range-thumb {
  inline-size: 1.25rem;
  block-size: 1.25rem;
  border-radius: 50%;
  border: 2px solid var(--card);
  background: var(--primary);
}

#wt2-root .wt2-range:focus-visible {
  outline: 2px solid var(--primary);
  outline-offset: 2px;
  border-radius: 0.4rem;
}

/* Morpheme & Derivation Badges (Sandbox 2) */
#wt2-root .wt2-morph-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.22rem 0.48rem;
  border-radius: 0.4rem;
  border: 1px solid var(--card-border);
  background: var(--card);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 13px;
  font-weight: 700;
  color: var(--foreground);
}

#wt2-root .wt2-edge-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.14rem 0.45rem;
  border-radius: 0.35rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 12px;
  font-weight: 700;
  border: 1px solid var(--border);
}

/* Mobile Input Zoom Prevention & Coarse-Pointer Touch Targets */
@media (max-width: 639px) {
  #wt2-root select,
  #wt2-root input[type="text"],
  #wt2-root input[type="search"] {
    font-size: 16px;
  }
}

@media (pointer: coarse) {
  #wt2-root button,
  #wt2-root .wt2-hood-summary,
  #wt2-root input[type="range"] {
    min-block-size: 44px;
  }
}

/* Progressive Scroll-Entry Reveal (Default Visible; Opt-In Motion Only) */
#wt2-root .wt2-reveal {
  opacity: 1;
}

@media (prefers-reduced-motion: no-preference) {
  @supports ((animation-timeline: view()) and (animation-range: entry)) {
    @keyframes wt2-card-enter {
      from {
        opacity: 0.88;
        transform: translateY(8px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    #wt2-root .wt2-reveal {
      animation: wt2-card-enter auto ease-out both;
      animation-timeline: view();
      animation-range: entry 0% cover 20%;
    }
  }
}
""".strip()


def _sandbox2_presets_data() -> dict[str, dict[str, object]]:
    """Structured step data for Sandbox 2 (Divergent Branch Stepper)."""
    return {
        "tonogenesis": {
            "label": "Coda-Loss Tonogenesis & Palatalization",
            "steps": [
                {
                    "t": "0.0 ky",
                    "note": "Proto-root N00 starts atonal with penultimate stress and a final glottal coda ʔ ready for tonogenesis.",
                    "a": {
                        "branch": "Root N00 → Branch A (Mainland Tonal)",
                        "form": "*k i p a ʔ",
                        "edge": "COPY",
                        "edgeColor": "var(--muted-foreground)",
                        "rule": "Proto-root baseline (Atonal · 2 syllables)",
                        "tone": "Atonal (S0)",
                        "syllables": ["[ˈk i]", "[p a ʔ] (heavy)"],
                        "morphs": [{"role": "root", "toks": ["k", "i", "p", "a", "ʔ"], "color": "var(--chart-1)"}],
                    },
                    "b": {
                        "branch": "Root N00 → Branch B (Peripheral Isolate)",
                        "form": "*k i p a ʔ",
                        "edge": "COPY",
                        "edgeColor": "var(--muted-foreground)",
                        "rule": "Proto-root baseline (Atonal · 2 syllables)",
                        "tone": "Atonal (S0)",
                        "syllables": ["[ˈk i]", "[p a ʔ] (heavy)"],
                        "morphs": [{"role": "root", "toks": ["k", "i", "p", "a", "ʔ"], "color": "var(--chart-1)"}],
                    },
                },
                {
                    "t": "0.7 ky",
                    "note": "Branch A palatalizes *k > tʃ before /i/, while isolated Branch B stays unchanged.",
                    "a": {
                        "branch": "Branch A (N00 → N01)",
                        "form": "*tʃ i p a ʔ",
                        "edge": "SUB",
                        "edgeColor": "var(--primary)",
                        "rule": "*k > tʃ / _ $FRONT_VOWEL",
                        "tone": "Atonal (S0)",
                        "syllables": ["[ˈtʃ i]", "[p a ʔ] (heavy)"],
                        "morphs": [{"role": "root", "toks": ["tʃ", "i", "p", "a", "ʔ"], "color": "var(--chart-1)"}],
                    },
                    "b": {
                        "branch": "Branch B (N00 → N02)",
                        "form": "*k i p a ʔ",
                        "edge": "COPY",
                        "edgeColor": "var(--muted-foreground)",
                        "rule": "Conservative retention (no law fired yet)",
                        "tone": "Atonal (S0)",
                        "syllables": ["[ˈk i]", "[p a ʔ] (heavy)"],
                        "morphs": [{"role": "root", "toks": ["k", "i", "p", "a", "ʔ"], "color": "var(--chart-1)"}],
                    },
                },
                {
                    "t": "1.6 ky",
                    "note": "Branch A drops *ʔ to dock high tone ⁵⁵ onto /a/, while Branch B voices intervocalic *p > b.",
                    "a": {
                        "branch": "Branch A (N01 → L01)",
                        "form": "tʃ i p a⁵⁵",
                        "edge": "TRANSPHON + DEL",
                        "edgeColor": "var(--chart-4)",
                        "rule": "Coda *ʔ > Ø ⇒ ToneAuto H (⁵⁵) docked on /a/",
                        "tone": "Simple/Complex (⁵⁵)",
                        "syllables": ["[tʃ i]", "[p a⁵⁵] (open)"],
                        "morphs": [{"role": "root", "toks": ["tʃ", "i", "p", "a", "⁵⁵"], "color": "var(--chart-1)"}],
                    },
                    "b": {
                        "branch": "Branch B (N02 → L03)",
                        "form": "*k i b a ʔ",
                        "edge": "SUB",
                        "edgeColor": "var(--primary)",
                        "rule": "$VOICELESS_STOP > $VOICED_STOP / V _ V",
                        "tone": "Atonal (S0)",
                        "syllables": ["[ˈk i]", "[b a ʔ] (heavy)"],
                        "morphs": [{"role": "root", "toks": ["k", "i", "b", "a", "ʔ"], "color": "var(--chart-1)"}],
                    },
                },
                {
                    "t": "2.6 ky",
                    "note": "Branch A spirantizes *p > v, while Branch B drops *ʔ atonally and closes max_coda to 0.",
                    "a": {
                        "branch": "Branch A Leaf (L01)",
                        "form": "tʃ i v a⁵⁵",
                        "edge": "SUB",
                        "edgeColor": "var(--primary)",
                        "rule": "*p > v / V _ V",
                        "tone": "Tonal (⁵⁵ on /a/)",
                        "syllables": ["[tʃ i]", "[v a⁵⁵] (open)"],
                        "morphs": [{"role": "root", "toks": ["tʃ", "i", "v", "a", "⁵⁵"], "color": "var(--chart-1)"}],
                    },
                    "b": {
                        "branch": "Branch B Leaf (L03)",
                        "form": "k i b a",
                        "edge": "DEL + PROSODY_SHIFT",
                        "edgeColor": "var(--chart-6)",
                        "rule": "*ʔ > Ø / _ # · max_coda: 1 → 0",
                        "tone": "Atonal (penultimate)",
                        "syllables": ["[ˈk i]", "[b a] (open)"],
                        "morphs": [{"role": "root", "toks": ["k", "i", "b", "a"], "color": "var(--chart-1)"}],
                    },
                },
            ],
        },
        "fusion": {
            "label": "Boundary Fusion, Lenition & Tone Redocking",
            "steps": [
                {
                    "t": "0.0 ky",
                    "note": "Compound *ka+pa³³-ti splits into opaque compound_stem, root, and transparent suffix across three morpheme slices.",
                    "a": {
                        "branch": "Root N00 → Branch A (Fusing)",
                        "form": "*k a + p a³³ - t i",
                        "edge": "COPY",
                        "edgeColor": "var(--muted-foreground)",
                        "rule": "3 morphs · + blocks prosody · - transparent",
                        "tone": "Complex (³³ on root /a/)",
                        "syllables": ["[k a]", "[ˈp a³³]", "[t i]"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a"], "color": "var(--chart-4)"},
                            {"boundary": "+"},
                            {"role": "root", "toks": ["p", "a", "³³"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["t", "i"], "color": "var(--chart-3)"},
                        ],
                    },
                    "b": {
                        "branch": "Root N00 → Branch B (Compounded)",
                        "form": "*k a + p a³³ - t i",
                        "edge": "COPY",
                        "edgeColor": "var(--muted-foreground)",
                        "rule": "3 morphs · + blocks prosody · - transparent",
                        "tone": "Complex (³³ on root /a/)",
                        "syllables": ["[k a]", "[ˈp a³³]", "[t i]"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a"], "color": "var(--chart-4)"},
                            {"boundary": "+"},
                            {"role": "root", "toks": ["p", "a", "³³"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["t", "i"], "color": "var(--chart-3)"},
                        ],
                    },
                },
                {
                    "t": "0.7 ky",
                    "note": "Branch A fuses + (FUSION), while Branch B keeps + intact and lenites *t > d across -.",
                    "a": {
                        "branch": "Branch A (N00 → N01)",
                        "form": "*k a p a³³ - t i",
                        "edge": "FUSION",
                        "edgeColor": "var(--chart-2)",
                        "rule": "+ > Ø (2 disjoint morph slices preserved)",
                        "tone": "Complex (³³ on root /a/)",
                        "syllables": ["[k a]", "[ˈp a³³]", "[t i]"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a"], "color": "var(--chart-4)"},
                            {"role": "root", "toks": ["p", "a", "³³"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["t", "i"], "color": "var(--chart-3)"},
                        ],
                    },
                    "b": {
                        "branch": "Branch B (N00 → N02)",
                        "form": "*k a + p a³³ - d i",
                        "edge": "SUB",
                        "edgeColor": "var(--primary)",
                        "rule": "*t > d / V _ V (crosses - boundary)",
                        "tone": "Complex (³³ on root /a/)",
                        "syllables": ["[k a]", "[ˈp a³³]", "[d i]"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a"], "color": "var(--chart-4)"},
                            {"boundary": "+"},
                            {"role": "root", "toks": ["p", "a", "³³"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["d", "i"], "color": "var(--chart-3)"},
                        ],
                    },
                },
                {
                    "t": "1.6 ky",
                    "note": "Fusion feeds intervocalic *p > b in Branch A, while Branch B trims final *i via uniqueness-point syncope.",
                    "a": {
                        "branch": "Branch A (N01 → L01)",
                        "form": "*k a b a³³ - t i",
                        "edge": "SUB",
                        "edgeColor": "var(--primary)",
                        "rule": "*p > b / V _ V (fed by FUSION)",
                        "tone": "Complex (³³ on root /a/)",
                        "syllables": ["[k a]", "[ˈb a³³]", "[t i]"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a"], "color": "var(--chart-4)"},
                            {"role": "root", "toks": ["b", "a", "³³"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["t", "i"], "color": "var(--chart-3)"},
                        ],
                    },
                    "b": {
                        "branch": "Branch B (N02 → L03)",
                        "form": "*k a + p a³³ d",
                        "edge": "DEL",
                        "edgeColor": "var(--warning)",
                        "rule": "*i > Ø / _ # (UP tail syncope; d becomes coda)",
                        "tone": "Complex (³³ on /a/)",
                        "syllables": ["[k a]", "[ˈp a³³ d] (heavy)"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a"], "color": "var(--chart-4)"},
                            {"boundary": "+"},
                            {"role": "root", "toks": ["p", "a", "³³"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["d"], "color": "var(--chart-3)"},
                        ],
                    },
                },
                {
                    "t": "2.6 ky",
                    "note": "Branch A deletes root /a/ so tone ³³ redocks leftward (REDOCK), while Branch B devoices final *-d > t.",
                    "a": {
                        "branch": "Branch A Leaf (L01)",
                        "form": "k a³³ b t i",
                        "edge": "DEL + REDOCK",
                        "edgeColor": "var(--chart-4)",
                        "rule": "*a > Ø / b _ · Tone ³³ redocks left onto [ka]",
                        "tone": "Redocked (³³ on /a₁/)",
                        "syllables": ["[ˈk a³³ b]", "[t i]"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a", "³³"], "color": "var(--chart-4)"},
                            {"role": "root", "toks": ["b"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["t", "i"], "color": "var(--chart-3)"},
                        ],
                    },
                    "b": {
                        "branch": "Branch B Leaf (L03)",
                        "form": "k a + p a³³ t",
                        "edge": "SUB",
                        "edgeColor": "var(--primary)",
                        "rule": "*d > t / _ # (final obstruent devoicing)",
                        "tone": "Complex (³³ on /a₂/)",
                        "syllables": ["[k a]", "[ˈp a³³ t] (heavy)"],
                        "morphs": [
                            {"role": "compound_stem", "toks": ["k", "a"], "color": "var(--chart-4)"},
                            {"boundary": "+"},
                            {"role": "root", "toks": ["p", "a", "³³"], "color": "var(--chart-1)"},
                            {"boundary": "-"},
                            {"role": "suffix", "toks": ["t"], "color": "var(--chart-3)"},
                        ],
                    },
                },
            ],
        },
    }


def _sandbox4_cases_data() -> list[dict[str, object]]:
    """Structured ceiling scenarios for Sandbox 4 (4 Identifiability Ceilings)."""
    return [
        {
            "title": "1. Strictly Identifiable",
            "badge": "VALIDATED (|F| = 1)",
            "badgeColor": "var(--success)",
            "root": "*k i p a ʔ",
            "node": "N00",
            "leaves": [
                {"id": "L01", "form": "tʃ i p a⁵⁵", "rule": "*k > tʃ / _ i · *ʔ > ⁵⁵"},
                {"id": "L02", "form": "tʃ i p a⁵⁵", "rule": "*k > tʃ / _ i · *ʔ > ⁵⁵"},
                {"id": "L03", "form": "k i b a", "rule": "*p > b / V_V · *ʔ > Ø"},
                {"id": "L04", "form": "k i b a", "rule": "*p > b / V_V · *ʔ > Ø"},
            ],
            "fiber": ["*k i p a ʔ"],
            "bayesExp": "100.0%",
            "tieBound": "100.0%",
            "mode": "IDENTIFIABLE (exact phonological inverse)",
            "explanation": "Branches keep *k and *p intact in complementary daughters, so replaying F_reg isolates a single proto-form (*k i p a ʔ).",
        },
        {
            "title": "2. Bijective Relabelling / Chain Shift",
            "badge": "UP TO RELABEL (|F| = 2)",
            "badgeColor": "var(--warning)",
            "root": "*p a t a",
            "node": "N00",
            "leaves": [
                {"id": "L01", "form": "f a t a", "rule": "Unmerged shift *p > f"},
                {"id": "L02", "form": "f a t a", "rule": "Unmerged shift *p > f"},
                {"id": "L03", "form": "f a d a", "rule": "*p > f · *t > d / V_V"},
                {"id": "L04", "form": "f a d a", "rule": "*p > f · *t > d / V_V"},
            ],
            "fiber": ["*p a t a", "*f a t a"],
            "bayesExp": "50.0% raw · 100.0% relabel",
            "tieBound": "100.0% (BOUNDARY_STRIPPED_RELABEL)",
            "mode": "IDENTIFIABLE_UP_TO_RELABEL (relabel_injective = True)",
            "explanation": "Unmerged *p > f preserves bijective contrast on Σ_N00; relabelling metrics credit structural accuracy at 100%.",
        },
        {
            "title": "3. Root Cladistic Tie (50/50)",
            "badge": "UNDERDETERMINED (|F| = 2)",
            "badgeColor": "var(--warning)",
            "root": "*m a",
            "node": "N00 (Blind)",
            "leaves": [
                {"id": "L01", "form": "m a - n i", "rule": "West clade suffix -ni"},
                {"id": "L02", "form": "m a - n i", "rule": "West clade suffix -ni"},
                {"id": "L03", "form": "m a", "rule": "East bare stem"},
                {"id": "L04", "form": "m a", "rule": "East bare stem"},
            ],
            "fiber": ["*m a", "*m a - n i"],
            "bayesExp": "50.0%",
            "tieBound": "50.0% (1 / 2)",
            "mode": "COMPLEMENTARY_GROUPING_AMBIGUITY",
            "explanation": "At a blind binary root, West -ni versus East Ø is symmetric (50/50) until an outgroup breaks the tie.",
        },
        {
            "title": "4. Pan-Family Merger",
            "badge": "UNDERDETERMINED (|F| = 2)",
            "badgeColor": "var(--error)",
            "root": "*q a l a",
            "node": "N00",
            "leaves": [
                {"id": "L01", "form": "k a l a", "rule": "*q, *k > k (pan-clade)"},
                {"id": "L02", "form": "k a l a", "rule": "*q, *k > k (pan-clade)"},
                {"id": "L03", "form": "k a l a", "rule": "*q, *k > k (pan-clade)"},
                {"id": "L04", "form": "k a l a", "rule": "*q, *k > k (pan-clade)"},
            ],
            "fiber": ["*q a l a", "*k a l a"],
            "bayesExp": "50.0%",
            "tieBound": "50.0% (1 / 2)",
            "mode": "PAN_CLADE_MERGER (relabel_injective = False)",
            "explanation": "Unconditional *q, *k > k erased the contrast everywhere; the Oracle logs the exact 50% Bayes ceiling.",
        },
    ]


def render_part2_js() -> str:
    """Return self-contained pure JS (no <script> wrapper) for Sandboxes 1-4."""
    sb2_json = json.dumps(_sandbox2_presets_data(), ensure_ascii=False, separators=(",", ":"))
    sb4_json = json.dumps(_sandbox4_cases_data(), ensure_ascii=False, separators=(",", ":"))

    return (
        "(function initWalkthroughPart2() {\n"
        "  const SB2_DATA = "
        + sb2_json
        + ";\n"
        "  const SB4_DATA = "
        + sb4_json
        + ";\n"
        + """
  const CHAO_DIGIT_MAP = { '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5' };

  function esc(str) {
    return String(str == null ? '' : str)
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

  function escHtmlWithTones(str) {
    return formatChaoSup(esc(str));
  }

  function formatChaoSvg(escapedSvgText) {
    if (!escapedSvgText) return '';
    const s = String(escapedSvgText);
    if (!/[¹²³⁴⁵]/.test(s)) return s;
    const parts = s.split(/([¹²³⁴⁵]+)/);
    let out = '';
    let shiftedUp = false;
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      if (!p) continue;
      if (/^[¹²³⁴⁵]+$/.test(p)) {
        let digits = '';
        for (let j = 0; j < p.length; j++) digits += CHAO_DIGIT_MAP[p[j]] || p[j];
        out += '<tspan class="chao-tone-svg"' + (shiftedUp ? '' : ' dy="-0.36em"') + '>' + digits + '</tspan>';
        shiftedUp = true;
      } else {
        out += shiftedUp ? ('<tspan dy="0.27em">' + p + '</tspan>') : p;
        shiftedUp = false;
      }
    }
    return out;
  }

  function escSvgWithTones(str) {
    return formatChaoSvg(esc(str));
  }

  function syncRangeTrack(el) {
    if (!el) return;
    const min = Number(el.min || 0);
    const max = Number(el.max || 100);
    const val = Number(el.value || 0);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    el.style.setProperty('--wt2-pct', pct.toFixed(1) + '%');
  }

  // -------------------------------------------------------------------------
  // Sandbox 1: Isolation & Contact Simulator
  // -------------------------------------------------------------------------
  function initSandbox1(root) {
    const btnMain = root.querySelector('#wt2-sb1-mainland');
    const btnIsl = root.querySelector('#wt2-sb1-island');
    const slider = root.querySelector('#wt2-sb1-dur');
    const valEl = root.querySelector('#wt2-sb1-dur-val');
    const treeSvg = root.querySelector('#wt2-sb1-tree-svg');
    const mapSvg = root.querySelector('#wt2-sb1-map-svg');
    const kpiBox = root.querySelector('#wt2-sb1-kpis');
    const capEl = root.querySelector('#wt2-sb1-caption');
    if (!btnMain || !btnIsl || !slider || !treeSvg || !mapSvg || !kpiBox) return;

    const state = { regime: 'mainland', dur: Number(slider.value || 2.2) };

    function computeMetrics() {
      const bw2 = 2 * 2.5 * 2.5;
      const peers = [
        [0.8, 0.9],
        [-0.7, 0.8],
        [-0.4, -0.9],
      ];
      const focalPos = state.regime === 'mainland' ? [0.6, -0.3] : [6.2, -1.8];
      const isIsland = state.regime === 'island';
      let cFocal = 0;
      for (const [px, py] of peers) {
        const dEuclid = Math.hypot(focalPos[0] - px, focalPos[1] - py);
        const dEff = isIsland ? 4.5 * Math.max(dEuclid, 3.0) : dEuclid;
        cFocal += Math.exp(-(dEff * dEff) / bw2);
      }
      const medianC = 1.05;
      const contactFactor = cFocal / medianC;
      const isolation = Math.min(1.0, Math.max(0.0, Math.exp(-contactFactor)));
      const betaIso = 0.45;
      const rPhon = Math.exp(-betaIso * isolation) / (isIsland ? 1.0 : 0.88);
      const rPhonIce = Math.exp(-0.95 * isolation);
      const expRules = 3.5 * state.dur * rPhon;
      const lexTurn = 1 - Math.exp(-0.14 * state.dur * rPhon);
      const pAreal = isIsland ? 0.0 : Math.min(0.45, 0.18 * 0.35 * contactFactor);
      return {
        isolation,
        contactFactor,
        rPhon,
        rPhonIce,
        expRules,
        lexTurn,
        pAreal,
        isIsland,
      };
    }

    function render() {
      syncRangeTrack(slider);
      const m = computeMetrics();
      const dur = state.dur;
      if (valEl) valEl.textContent = dur.toFixed(1) + ' ky';
      slider.setAttribute('aria-valuetext', dur.toFixed(1) + ' thousand years');

      btnMain.classList.toggle('wt2-seg-active', !m.isIsland);
      btnMain.setAttribute('aria-pressed', !m.isIsland ? 'true' : 'false');
      btnIsl.classList.toggle('wt2-seg-active', m.isIsland);
      btnIsl.setAttribute('aria-pressed', m.isIsland ? 'true' : 'false');

      const xTip = 304;
      const xL03Split = Math.max(76, xTip - dur * 57);
      const focalCol = m.isIsland ? 'var(--warning)' : 'var(--chart-2)';
      const nTicks = Math.max(1, Math.min(18, Math.round(m.expRules)));
      let tickLines = '';
      for (let i = 1; i <= nTicks; i++) {
        const tx = xL03Split + (i / (nTicks + 1)) * (xTip - xL03Split);
        tickLines += '<line x1="' + tx.toFixed(1) + '" y1="138" x2="' + tx.toFixed(1) + '" y2="150" stroke="' + focalCol + '" stroke-width="1.8" />';
      }
      const badgeX = Math.min(200, Math.max(82, xL03Split + 8));
      const contactArc = !m.isIsland
        ? '<path d="M 284 92 Q 298 118 284 144" fill="none" stroke="var(--chart-4)" stroke-width="1.8" stroke-dasharray="3 3" />' +
          '<text x="278" y="121" text-anchor="end" font-size="14.5" font-weight="600" fill="var(--chart-4)">diffusion</text>'
        : '<rect x="' + badgeX.toFixed(1) + '" y="112" width="116" height="22" rx="4" fill="var(--card)" stroke="var(--warning)" stroke-width="1" />' +
          '<text x="' + (badgeX + 58).toFixed(1) + '" y="128" text-anchor="middle" font-size="14" font-weight="600" fill="var(--warning)">Island jump</text>';

      treeSvg.innerHTML =
        '<text x="30" y="18" font-size="14.5" font-weight="600" fill="var(--muted-foreground)">t = 0 ky</text>' +
        '<text x="298" y="18" text-anchor="end" font-size="14.5" font-weight="600" fill="var(--muted-foreground)">t = 4.0 ky</text>' +
        '<line x1="30" y1="24" x2="298" y2="24" stroke="var(--border)" stroke-width="1" />' +
        '<path d="M 30 114 L 70 114 L 70 68 L 150 68" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 70 114 L 70 166 L ' + xL03Split.toFixed(1) + ' 166" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 150 68 L 150 46 L 298 46" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 150 68 L 150 90 L 298 90" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M ' + xL03Split.toFixed(1) + ' 166 L ' + xL03Split.toFixed(1) + ' 194 L 298 194" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M ' + xL03Split.toFixed(1) + ' 166 L ' + xL03Split.toFixed(1) + ' 144 L 298 144" fill="none" stroke="' + focalCol + '" stroke-width="3" ' + (m.isIsland ? 'stroke-dasharray="6 3"' : '') + ' />' +
        tickLines + contactArc +
        '<circle cx="30" cy="114" r="4" fill="var(--primary)" />' +
        '<text x="22" y="102" font-size="14.5" font-weight="700" fill="var(--primary)">N00</text>' +
        '<circle cx="' + xL03Split.toFixed(1) + '" cy="166" r="4" fill="var(--foreground)" />' +
        '<text x="306" y="51" font-size="14.5" fill="var(--muted-foreground)">L01</text>' +
        '<text x="306" y="95" font-size="14.5" fill="var(--muted-foreground)">L02</text>' +
        '<text x="306" y="149" font-size="15" font-weight="700" fill="' + focalCol + '">L03★</text>' +
        '<text x="306" y="199" font-size="14.5" fill="var(--muted-foreground)">L04</text>' +
        '<text x="30" y="218" font-size="14" fill="var(--muted-foreground)">Duration: ' + dur.toFixed(1) + ' ky · ~' + m.expRules.toFixed(1) + ' laws</text>';

      const cx = 148;
      const cy = 114;
      const R = 90;
      const Rmain = 56;
      const fx = m.isIsland ? 290 : 166;
      const fy = m.isIsland ? 70 : 122;
      const halo = '<circle cx="' + fx + '" cy="' + fy + '" r="34" fill="' + focalCol + '" fill-opacity="0.16" stroke="' + focalCol + '" stroke-width="1" stroke-dasharray="3 3" />';
      const links = !m.isIsland
        ? '<line x1="126" y1="84" x2="166" y2="122" stroke="var(--chart-4)" stroke-width="1.6" stroke-dasharray="3 2" />' +
          '<line x1="176" y1="90" x2="166" y2="122" stroke="var(--chart-4)" stroke-width="1.6" stroke-dasharray="3 2" />' +
          '<line x1="132" y1="146" x2="166" y2="122" stroke="var(--chart-4)" stroke-width="1.6" stroke-dasharray="3 2" />'
        : '<path d="M 152 128 Q 220 74 282 72" fill="none" stroke="var(--warning)" stroke-width="2" stroke-dasharray="5 3" />' +
          '<path d="M 222 46 Q 238 112 222 180" fill="none" stroke="var(--error)" stroke-width="2" stroke-dasharray="4 4" />' +
          '<text x="230" y="178" font-size="14" font-weight="700" fill="var(--error)">4.5× barrier</text>';

      mapSvg.innerHTML =
        '<circle cx="' + cx + '" cy="' + cy + '" r="' + R + '" fill="none" stroke="var(--border)" stroke-width="1.4" />' +
        '<circle cx="' + cx + '" cy="' + cy + '" r="' + Rmain + '" fill="none" stroke="var(--border)" stroke-width="1.1" stroke-dasharray="5 4" />' +
        '<text x="' + (cx - R + 2) + '" y="22" font-size="14.5" fill="var(--muted-foreground)">Bounded OU Disk (R)</text>' +
        halo + links +
        '<text x="' + cx + '" y="' + (cy + 5) + '" text-anchor="middle" font-size="15" font-weight="700" fill="var(--primary)">★</text>' +
        '<circle cx="126" cy="84" r="5" fill="var(--muted-foreground)" /><text x="98" y="80" font-size="14" fill="var(--muted-foreground)">L01</text>' +
        '<circle cx="176" cy="90" r="5" fill="var(--muted-foreground)" /><text x="184" y="88" font-size="14" fill="var(--muted-foreground)">L02</text>' +
        '<circle cx="132" cy="146" r="5" fill="var(--muted-foreground)" /><text x="98" y="160" font-size="14" fill="var(--muted-foreground)">L04</text>' +
        '<circle cx="' + fx + '" cy="' + fy + '" r="7" fill="' + focalCol + '" stroke="var(--card)" stroke-width="2" />' +
        '<text x="' + (fx + (m.isIsland ? 0 : 12)) + '" y="' + (fy + (m.isIsland ? 26 : 5)) + '" text-anchor="' + (m.isIsland ? 'middle' : 'start') + '" font-size="15" font-weight="700" fill="' + focalCol + '">L03</text>';

      const kpis = [
        { label: 'Isolation Score (s̄)', val: m.isolation.toFixed(2), sub: m.isIsland ? 'Barrier isolate' : 'Dense contact' },
        { label: 'Clock Multiplier', val: m.rPhon.toFixed(2) + '×', sub: m.isIsland ? 'Icelandic: ' + m.rPhonIce.toFixed(2) + '×' : 'Accelerated hub' },
        { label: 'Expected Sound Laws', val: m.expRules.toFixed(1), sub: '3.5 / ky × r_phon' },
        { label: 'Areal / Lex Drift', val: (m.pAreal * 100).toFixed(1) + '% / ' + (m.lexTurn * 100).toFixed(0) + '%', sub: 'Wave / turnover' },
      ];
      kpiBox.innerHTML = kpis.map(k =>
        '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg px-3 py-2">' +
        '  <div class="text-xs text-[var(--muted-foreground)]">' + esc(k.label) + '</div>' +
        '  <div class="text-sm font-mono font-bold tabular-nums text-[var(--foreground)] mt-0.5">' + esc(k.val) + '</div>' +
        '  <div class="text-xs text-[var(--muted-foreground)] mt-0.5">' + esc(k.sub) + '</div>' +
        '</div>'
      ).join('');

      if (capEl) {
        capEl.textContent = m.isIsland
          ? '4.5× barrier drops contact near zero (s̄ = ' + m.isolation.toFixed(2) + '), slowing L03’s clock and blocking areal waves over ' + dur.toFixed(1) + ' ky.'
          : 'Overlapping neighbors keep L03 central (s̄ = ' + m.isolation.toFixed(2) + '), accelerating sound laws and driving ' + (m.pAreal * 100).toFixed(1) + '% Sprachbund diffusion.';
      }
    }

    btnMain.addEventListener('click', () => { state.regime = 'mainland'; render(); });
    btnIsl.addEventListener('click', () => { state.regime = 'island'; render(); });
    slider.addEventListener('input', () => { state.dur = Number(slider.value); render(); });
    render();
  }

  // -------------------------------------------------------------------------
  // Sandbox 2: Chronological Divergent Branch Stepper
  // -------------------------------------------------------------------------
  function initSandbox2(root) {
    const btnA = root.querySelector('#wt2-sb2-preset-a');
    const btnB = root.querySelector('#wt2-sb2-preset-b');
    const prevBtn = root.querySelector('#wt2-sb2-prev');
    const nextBtn = root.querySelector('#wt2-sb2-next');
    const stageEl = root.querySelector('#wt2-sb2-stage');
    const noteEl = root.querySelector('#wt2-sb2-note');
    const stepPills = Array.from(root.querySelectorAll('[data-sb2-step]'));
    if (!btnA || !btnB || !stageEl || !noteEl) return;

    const state = { preset: 'tonogenesis', step: 0 };

    function renderMorphChips(morphs) {
      return (morphs || []).map(m => {
        if (m.boundary) {
          const bCol = m.boundary === '+' ? 'var(--warning)' : 'var(--chart-2)';
          return '<span class="px-1.5 py-0.5 rounded bg-[var(--secondary)] font-mono text-xs font-bold" style="color:' + bCol + '" title="' + (m.boundary === '+' ? 'Opaque compound boundary' : 'Transparent affix boundary') + '">' + esc(m.boundary) + '</span>';
        }
        return '<span class="wt2-morph-chip" style="border-color:' + m.color + '">' +
          '<span class="text-xs font-sans font-semibold" style="color:' + m.color + '">' + esc(m.role) + '</span>' +
          '<span>' + escHtmlWithTones((m.toks || []).join(' ')) + '</span>' +
          '</span>';
      }).join(' ');
    }

    function renderBranchCard(side) {
      const sylChips = (side.syllables || []).map(s =>
        '<span class="px-2 py-0.5 rounded bg-[var(--secondary)] text-xs font-mono text-[var(--foreground)]">' + escHtmlWithTones(s) + '</span>'
      ).join(' ');
      return (
        '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3.5 space-y-2.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
        '    <span class="text-xs font-semibold text-[var(--muted-foreground)]">' + esc(side.branch) + '</span>' +
        '    <span class="wt2-edge-badge" style="border-color:' + side.edgeColor + ';color:' + side.edgeColor + '">' + esc(side.edge) + '</span>' +
        '  </div>' +
        '  <div class="text-lg font-mono font-bold text-[var(--foreground)]">' + escHtmlWithTones(side.form) + '</div>' +
        '  <div class="text-xs font-mono text-[var(--code-foreground)]">' + escHtmlWithTones(side.rule) + '</div>' +
        '  <div class="space-y-1.5 pt-1">' +
        '    <div class="text-xs text-[var(--muted-foreground)]">Tiers 1–3 (Segments, Morphs, ToneAuto):</div>' +
        '    <div class="flex flex-wrap items-center gap-1.5">' + renderMorphChips(side.morphs) + '</div>' +
        '    <div class="text-xs text-[var(--muted-foreground)] pt-1">Tier 4 (Syllables) &amp; Prosody: <strong class="text-[var(--foreground)]">' + escHtmlWithTones(side.tone) + '</strong></div>' +
        '    <div class="flex flex-wrap items-center gap-1.5">' + sylChips + '</div>' +
        '  </div>' +
        '</div>'
      );
    }

    function render() {
      const data = SB2_DATA[state.preset] || SB2_DATA.tonogenesis;
      const steps = data.steps || [];
      const cur = steps[state.step] || steps[0];

      btnA.classList.toggle('wt2-seg-active', state.preset === 'tonogenesis');
      btnA.setAttribute('aria-pressed', state.preset === 'tonogenesis' ? 'true' : 'false');
      btnB.classList.toggle('wt2-seg-active', state.preset === 'fusion');
      btnB.setAttribute('aria-pressed', state.preset === 'fusion' ? 'true' : 'false');

      stepPills.forEach(p => {
        const idx = Number(p.getAttribute('data-sb2-step'));
        const act = idx === state.step;
        p.classList.toggle('wt2-step-active', act);
        p.setAttribute('aria-pressed', act ? 'true' : 'false');
      });

      if (prevBtn) prevBtn.disabled = state.step <= 0;
      if (nextBtn) nextBtn.disabled = state.step >= steps.length - 1;

      stageEl.innerHTML = renderBranchCard(cur.a) + renderBranchCard(cur.b);
      noteEl.innerHTML = '<strong class="text-[var(--foreground)]">t = ' + esc(cur.t) + ':</strong> ' + escHtmlWithTones(cur.note);
    }

    btnA.addEventListener('click', () => { state.preset = 'tonogenesis'; state.step = 0; render(); });
    btnB.addEventListener('click', () => { state.preset = 'fusion'; state.step = 0; render(); });
    stepPills.forEach(p => {
      p.addEventListener('click', () => { state.step = Number(p.getAttribute('data-sb2-step') || 0); render(); });
    });
    if (prevBtn) prevBtn.addEventListener('click', () => { if (state.step > 0) { state.step--; render(); } });
    if (nextBtn) nextBtn.addEventListener('click', () => { const maxS = (SB2_DATA[state.preset].steps || []).length - 1; if (state.step < maxS) { state.step++; render(); } });
    render();
  }

  // -------------------------------------------------------------------------
  // Sandbox 3: Early Loan vs. Late Loan Time-Machine
  // -------------------------------------------------------------------------
  function initSandbox3(root) {
    const slider = root.querySelector('#wt2-sb3-time');
    const valEl = root.querySelector('#wt2-sb3-time-val');
    const earlyBtn = root.querySelector('#wt2-sb3-early');
    const lateBtn = root.querySelector('#wt2-sb3-late');
    const svgEl = root.querySelector('#wt2-sb3-svg');
    const cardsEl = root.querySelector('#wt2-sb3-cards');
    const metaEl = root.querySelector('#wt2-sb3-meta');
    if (!slider || !svgEl || !cardsEl || !metaEl) return;

    function render() {
      syncRangeTrack(slider);
      const tLoan = Number(slider.value || 0.9);
      const totalDepth = 3.2;
      const loanAge = Math.max(0, Math.min(1, (totalDepth - tLoan) / totalDepth));
      const isCryptic = loanAge >= 0.35;
      const caughtPal = tLoan < 1.6;
      const caughtLen = tLoan < 2.2;

      if (valEl) valEl.textContent = tLoan.toFixed(1) + ' ky';
      slider.setAttribute('aria-valuetext', tLoan.toFixed(1) + ' thousand years');
      if (earlyBtn) earlyBtn.classList.toggle('wt2-seg-active', tLoan <= 1.5);
      if (lateBtn) lateBtn.classList.toggle('wt2-seg-active', tLoan >= 2.2);

      const surface = (caughtPal ? 'tʃ i ' : 'k i ') + (caughtLen ? 'v a ' : 'p a ') + 't ə s';
      const stratumLabel = caughtPal
        ? 'Early Cryptic Stratum (looks native!)'
        : (caughtLen ? 'Middle Stratum (partial shift)' : 'Late Transparent Stratum');
      const stratumCol = isCryptic ? 'var(--warning)' : 'var(--chart-4)';

      const x0 = 42;
      const x1 = 538;
      const xAt = t => x0 + (t / totalDepth) * (x1 - x0);
      const xLoan = xAt(tLoan);
      const xPal = xAt(1.6);
      const xCut = xAt(2.08);
      const xLen = xAt(2.2);

      svgEl.innerHTML =
        '<defs><marker id="wt2-sb3-arr" viewBox="0 0 10 10" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="' + stratumCol + '" /></marker></defs>' +
        '<rect x="' + x0 + '" y="48" width="' + (xCut - x0).toFixed(1) + '" height="66" rx="4" fill="var(--warning)" fill-opacity="0.09" />' +
        '<text x="' + ((x0 + xCut) / 2).toFixed(1) + '" y="132" text-anchor="middle" font-size="12" font-weight="600" fill="var(--warning)">Cryptic Stratum (age ≥ 0.35)</text>' +
        '<text x="' + ((xCut + x1) / 2).toFixed(1) + '" y="132" text-anchor="middle" font-size="12" font-weight="600" fill="var(--chart-4)">Late Transparent (age &lt; 0.35)</text>' +
        '<line x1="' + x0 + '" y1="90" x2="' + x1 + '" y2="90" stroke="var(--foreground)" stroke-width="2.5" />' +
        '<circle cx="' + x0 + '" cy="90" r="4.5" fill="var(--primary)" /><text x="' + x0 + '" y="154" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">t=0.0</text>' +
        '<circle cx="' + x1 + '" cy="90" r="4.5" fill="var(--foreground)" /><text x="' + x1 + '" y="154" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">3.2 ky (L03)</text>' +
        '<line x1="' + xLoan.toFixed(1) + '" y1="24" x2="' + xLoan.toFixed(1) + '" y2="83" stroke="' + stratumCol + '" stroke-width="2.5" stroke-dasharray="4 3" marker-end="url(#wt2-sb3-arr)" />' +
        '<line x1="' + xPal.toFixed(1) + '" y1="54" x2="' + xPal.toFixed(1) + '" y2="112" stroke="var(--primary)" stroke-width="2" />' +
        '<text x="' + xPal.toFixed(1) + '" y="46" text-anchor="middle" font-size="12" font-weight="700" fill="var(--primary)" style="paint-order:stroke;stroke:var(--content);stroke-width:5px;stroke-linejoin:round;">1.6 ky: *k &gt; tʃ / _i</text>' +
        '<line x1="' + xLen.toFixed(1) + '" y1="54" x2="' + xLen.toFixed(1) + '" y2="112" stroke="var(--chart-2)" stroke-width="2" />' +
        '<text x="' + (xLen + 6).toFixed(1) + '" y="46" text-anchor="start" font-size="12" font-weight="700" fill="var(--chart-2)" style="paint-order:stroke;stroke:var(--content);stroke-width:5px;stroke-linejoin:round;">2.2 ky: *p &gt; v / V_V</text>' +
        '<line x1="' + xCut.toFixed(1) + '" y1="48" x2="' + xCut.toFixed(1) + '" y2="116" stroke="var(--warning)" stroke-width="1.4" stroke-dasharray="4 3" />' +
        '<rect x="' + Math.max(8, Math.min(444, xLoan - 66)).toFixed(1) + '" y="4" width="132" height="22" rx="11" fill="var(--card)" stroke="' + stratumCol + '" stroke-width="1.5" />' +
        '<text x="' + Math.max(74, Math.min(510, xLoan)).toFixed(1) + '" y="19" text-anchor="middle" font-size="12" font-weight="700" fill="' + stratumCol + '">LOAN @ ' + tLoan.toFixed(1) + ' ky</text>';

      cardsEl.innerHTML =
        '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3 space-y-1">' +
        '  <div class="text-xs text-[var(--muted-foreground)]">1. Donor Form (L02)</div>' +
        '  <div class="text-base font-mono font-bold text-[var(--foreground)]">*k i p a t s</div>' +
        '  <div class="text-xs text-[var(--muted-foreground)]">Coda -ts violates L03 max_coda=1</div>' +
        '</div>' +
        '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3 space-y-1">' +
        '  <div class="text-xs text-[var(--muted-foreground)]">2. Phonotactic Repair</div>' +
        '  <div class="text-base font-mono font-bold text-[var(--chart-2)]">*k i . p a . t ə s</div>' +
        '  <div class="text-xs text-[var(--muted-foreground)]">75% epenthesis inserts ə</div>' +
        '</div>' +
        '<div class="bg-[var(--content)] border rounded-lg p-3 space-y-1" style="border-color:' + stratumCol + '">' +
        '  <div class="text-xs font-semibold" style="color:' + stratumCol + '">3. Surface Reflex (L03)</div>' +
        '  <div class="text-base font-mono font-bold text-[var(--foreground)]">' + esc(surface) + '</div>' +
        '  <div class="text-xs text-[var(--muted-foreground)]">' + esc(stratumLabel) + '</div>' +
        '</div>';

      metaEl.innerHTML =
        '<div class="flex flex-wrap items-center gap-x-4 gap-y-1">' +
        '  <span><strong class="text-[var(--foreground)]">loan_age:</strong> <code class="font-mono">' + loanAge.toFixed(2) + '</code> (≥0.35 cryptic)</span>' +
        '  <span><strong class="text-[var(--foreground)]">Cognacy:</strong> <code class="font-mono">' + (isCryptic ? 'Lumped with donor' : 'Separate ETY_LOAN_*') + '</code></span>' +
        '  <span><strong class="text-[var(--foreground)]">Laws:</strong> <code class="font-mono">' + (caughtPal ? 'Palatalization + Lenition' : (caughtLen ? 'Lenition only' : 'Post-shift')) + '</code></span>' +
        '</div>';
    }

    slider.addEventListener('input', render);
    if (earlyBtn) earlyBtn.addEventListener('click', () => { slider.value = '0.9'; render(); });
    if (lateBtn) lateBtn.addEventListener('click', () => { slider.value = '2.5'; render(); });
    render();
  }

  // -------------------------------------------------------------------------
  // Sandbox 4: The 4 Identifiability Ceilings
  // -------------------------------------------------------------------------
  function initSandbox4(root) {
    const tablist = root.querySelector('#wt2-sb4-tablist');
    const tabs = Array.from(root.querySelectorAll('[data-sb4-tab]'));
    const panel = root.querySelector('#wt2-sb4-panel');
    const svgEl = root.querySelector('#wt2-sb4-svg');
    const detailEl = root.querySelector('#wt2-sb4-detail');
    if (!tablist || !tabs.length || !panel || !svgEl || !detailEl) return;

    let activeIdx = 0;

    function selectTab(idx, focusTab) {
      activeIdx = Math.max(0, Math.min(SB4_DATA.length - 1, idx));
      const c = SB4_DATA[activeIdx];

      tabs.forEach((t, i) => {
        const sel = i === activeIdx;
        t.setAttribute('aria-selected', sel ? 'true' : 'false');
        t.setAttribute('tabindex', sel ? '0' : '-1');
        if (sel) panel.setAttribute('aria-labelledby', t.id);
      });
      if (focusTab && tabs[activeIdx]) {
        tabs[activeIdx].focus();
      }

      const leafYs = [24, 62, 110, 148];
      let leafSvg = '';
      c.leaves.forEach((lf, i) => {
        const y = leafYs[i];
        const yParent = i < 2 ? 43 : 129;
        leafSvg +=
          '<path d="M 142 ' + yParent + ' L 142 ' + y + ' L 184 ' + y + '" fill="none" stroke="var(--border)" stroke-width="1.8" />' +
          '<circle cx="184" cy="' + y + '" r="3.5" fill="var(--foreground)" />' +
          '<text x="192" y="' + (y + 5) + '" font-size="14.5" font-family="monospace" font-weight="700" fill="var(--foreground)">' + escSvgWithTones(lf.id + ': ' + lf.form) + '</text>';
      });

      svgEl.innerHTML =
        '<path d="M 102 86 L 120 86 L 120 43 L 142 43" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 120 86 L 120 129 L 142 129" fill="none" stroke="var(--border)" stroke-width="2" />' +
        leafSvg +
        '<rect x="4" y="62" width="98" height="48" rx="6" fill="var(--card)" stroke="' + c.badgeColor + '" stroke-width="2" />' +
        '<text x="53" y="81" text-anchor="middle" font-size="14" font-weight="700" fill="' + c.badgeColor + '">' + esc(c.node) + '</text>' +
        '<text x="53" y="101" text-anchor="middle" font-size="14.5" font-family="monospace" font-weight="700" fill="var(--foreground)">' + escSvgWithTones(c.root) + '</text>' +
        '<text x="122" y="34" text-anchor="middle" font-size="14" fill="var(--muted-foreground)">N01</text>' +
        '<text x="122" y="148" text-anchor="middle" font-size="14" fill="var(--muted-foreground)">N02</text>';

      const fiberHtml = c.fiber.map(f =>
        '<span class="px-2 py-0.5 rounded font-mono text-xs font-bold border" style="border-color:' + c.badgeColor + ';color:' + c.badgeColor + '">' + escHtmlWithTones(f) + '</span>'
      ).join(' ');

      detailEl.innerHTML =
        '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3.5 space-y-2.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2">' +
        '    <span class="text-sm font-bold text-[var(--foreground)]">' + esc(c.title) + '</span>' +
        '    <span class="px-2 py-0.5 rounded text-xs font-mono font-bold border" style="border-color:' + c.badgeColor + ';color:' + c.badgeColor + '">' + esc(c.badge) + '</span>' +
        '  </div>' +
        '  <div class="text-xs text-[var(--muted-foreground)]">Oracle Mode: <code class="font-mono text-[var(--code-foreground)]">' + escHtmlWithTones(c.mode) + '</code></div>' +
        '  <div><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Counterfactual Replay Fiber |F|</div><div class="flex flex-wrap gap-1.5">' + fiberHtml + '</div></div>' +
        '  <div class="grid grid-cols-2 gap-2 pt-1">' +
        '    <div class="p-2 rounded border border-[var(--card-border)] bg-[var(--card)]">' +
        '      <div class="text-xs text-[var(--muted-foreground)]">Bayes Tie Expectation</div>' +
        '      <div class="text-xs sm:text-sm font-mono font-bold text-[var(--foreground)]">' + esc(c.bayesExp) + '</div>' +
        '    </div>' +
        '    <div class="p-2 rounded border border-[var(--card-border)] bg-[var(--card)]">' +
        '      <div class="text-xs text-[var(--muted-foreground)]">Exact Upper Bound</div>' +
        '      <div class="text-xs sm:text-sm font-mono font-bold text-[var(--foreground)]">' + esc(c.tieBound) + '</div>' +
        '    </div>' +
        '  </div>' +
        '  <p class="text-xs text-[var(--foreground)] leading-relaxed">' + escHtmlWithTones(c.explanation) + '</p>' +
        '</div>';
    }

    tabs.forEach((tab, idx) => {
      tab.addEventListener('click', () => selectTab(idx, false));
      tab.addEventListener('keydown', ev => {
        if (ev.key === 'ArrowRight') { ev.preventDefault(); selectTab((idx + 1) % tabs.length, true); }
        else if (ev.key === 'ArrowLeft') { ev.preventDefault(); selectTab((idx - 1 + tabs.length) % tabs.length, true); }
        else if (ev.key === 'Home') { ev.preventDefault(); selectTab(0, true); }
        else if (ev.key === 'End') { ev.preventDefault(); selectTab(tabs.length - 1, true); }
      });
    });

    selectTab(0, false);
  }

  function boot() {
    const root = document.getElementById('wt2-root');
    if (!root || root.dataset.wt2Init === '1') return;
    root.dataset.wt2Init = '1';
    initSandbox1(root);
    initSandbox2(root);
    initSandbox3(root);
    initSandbox4(root);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
""".strip()
    )


__all__ = [
    "PART2_CHAPTERS",
    "get_part2_chapters",
    "render_part2_css",
    "render_part2_html",
    "render_part2_js",
]
