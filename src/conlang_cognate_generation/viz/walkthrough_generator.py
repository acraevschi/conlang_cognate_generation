"""Interactive Part II scrollytelling walkthrough for SynthPhylo v0.4.

Generates the five-chapter causal walkthrough (``wt2-ch1`` .. ``wt2-ch5``)
explaining how ``SynthPhylo v0.4`` synthesizes de-contaminated language families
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


def _chapter_header(chapter: dict[str, str], subtitle: str) -> str:
    return (
        '<header class="wt2-ch-head space-y-2 pb-4 border-b border-[var(--card-border)]">\n'
        '  <div class="flex flex-wrap items-center gap-2">\n'
        f'    <span class="wt2-pill wt2-pill-primary font-mono">PART II · CHAPTER {_esc(chapter["number"])}</span>\n'
        f'    <span class="wt2-pill wt2-pill-muted">{_esc(chapter["short_label"])}</span>\n'
        "  </div>\n"
        f'  <h2 class="text-xl sm:text-2xl font-bold tracking-tight text-[var(--foreground)]">{_esc(chapter["title"])}</h2>\n'
        f'  <p class="text-sm text-[var(--muted-foreground)] max-w-3xl leading-relaxed">{subtitle}</p>\n'
        "</header>"
    )


def _under_the_hood(summary_label: str, body_html: str) -> str:
    """Render an accessible native <details> drawer without headings inside <summary>."""
    return (
        '<details class="wt2-hood">\n'
        f'  <summary class="wt2-hood-summary"><span class="wt2-hood-tag">Under the Hood</span><span>{summary_label}</span></summary>\n'
        f'  <div class="wt2-hood-body space-y-3 text-xs sm:text-sm text-[var(--muted-foreground)] leading-relaxed">\n'
        f"    {body_html}\n"
        "  </div>\n"
        "</details>"
    )


def _math_block(eq_display: str, read_as: str, action_note: str) -> str:
    return (
        '<div class="wt2-math-box space-y-1.5">\n'
        f'  <div class="font-mono text-xs sm:text-sm text-[var(--code-foreground)] overflow-x-auto whitespace-nowrap pb-0.5">{eq_display}</div>\n'
        f'  <p class="text-xs text-[var(--foreground)]"><strong class="font-semibold">Read this as:</strong> {read_as}</p>\n'
        f'  <p class="text-xs text-[var(--muted-foreground)]">{action_note}</p>\n'
        "</div>"
    )


def _ch1_pipeline_svg() -> str:
    """Render the Ch. 1 empirical-priors-to-OPEN-blueprint causal DAG."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-3">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="SynthPhylo v0.4 Empirical Priors to Dynamic Root Blueprint Pipeline">\n'
        '    <svg viewBox="0 0 600 236" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Causal pipeline from empirical cross-linguistic databases to dynamic open root blueprint and separated random streams">\n'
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
        '      <text x="12" y="16" font-size="12.5" font-weight="700" fill="var(--muted-foreground)">1. BUNDLED TYPOLOGY PRIORS</text>\n'
        '      <text x="226" y="16" font-size="12.5" font-weight="700" fill="var(--primary)">2. OPEN ROOT BLUEPRINT</text>\n'
        '      <text x="424" y="16" font-size="12.5" font-weight="700" fill="var(--muted-foreground)">3. ISOLATED CRN TRACKS</text>\n'
        "\n"
        '      <!-- Source nodes (grey base) -->\n'
        '      <rect x="12" y="28" width="174" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="47" font-size="13" font-weight="600" fill="var(--foreground)">Index Diachronica</text>\n'
        '      <text x="22" y="64" font-size="12" fill="var(--muted-foreground)">40 clades · 9,070 laws</text>\n'
        "\n"
        '      <rect x="12" y="80" width="174" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="99" font-size="13" font-weight="600" fill="var(--foreground)">BDPROTO &amp; PHOIBLE</text>\n'
        '      <text x="22" y="116" font-size="12" fill="var(--muted-foreground)">3,246 inventories</text>\n'
        "\n"
        '      <rect x="12" y="132" width="174" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="151" font-size="13" font-weight="600" fill="var(--foreground)">WALS 13A/12A · tono_db</text>\n'
        '      <text x="22" y="168" font-size="12" fill="var(--muted-foreground)">Tone &amp; syllable priors</text>\n'
        "\n"
        '      <rect x="12" y="184" width="174" height="44" rx="6" fill="var(--content)" stroke="var(--border)" stroke-width="1.2" />\n'
        '      <text x="22" y="203" font-size="13" font-weight="600" fill="var(--foreground)">Lexibank · WOLD · CLICS³</text>\n'
        '      <text x="22" y="220" font-size="12" fill="var(--muted-foreground)">2.47M forms · 75 clusters</text>\n'
        "\n"
        '      <!-- Arrows into Blueprint -->\n'
        '      <path d="M 186 50 C 204 50, 204 88, 222 88" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        '      <path d="M 186 102 C 204 102, 204 110, 222 110" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        '      <path d="M 186 154 C 204 154, 204 140, 222 140" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        '      <path d="M 186 206 C 204 206, 204 166, 222 166" fill="none" stroke="var(--muted-foreground)" stroke-width="1.4" marker-end="url(#wt2-arr-grey)" />\n'
        "\n"
        '      <!-- Focal OPEN Blueprint node -->\n'
        '      <rect x="226" y="54" width="156" height="142" rx="8" fill="var(--accent)" stroke="var(--primary)" stroke-width="2" />\n'
        '      <text x="238" y="78" font-size="13.5" font-weight="700" fill="var(--primary)">N00 Proto-Root</text>\n'
        '      <text x="238" y="100" font-size="12.5" fill="var(--foreground)">• C/V &amp; tone system</text>\n'
        '      <text x="238" y="121" font-size="12.5" fill="var(--foreground)">• Morph profile &amp; cells</text>\n'
        '      <text x="238" y="142" font-size="12.5" fill="var(--foreground)">• CONCEPT_001..100</text>\n'
        '      <text x="238" y="163" font-size="12.5" fill="var(--foreground)">• 3× POOL_0001..300</text>\n'
        '      <text x="238" y="184" font-size="12" font-weight="600" fill="var(--primary)">SHA-256 CRN Seeds</text>\n'
        "\n"
        '      <!-- Outgoing CRN track arrows -->\n'
        '      <path d="M 382 96 C 402 96, 402 74, 420 74" fill="none" stroke="var(--chart-2)" stroke-width="1.8" marker-end="url(#wt2-arr-c2)" />\n'
        '      <path d="M 382 152 C 402 152, 402 174, 420 174" fill="none" stroke="var(--primary)" stroke-width="1.8" marker-end="url(#wt2-arr-prim)" />\n'
        "\n"
        '      <!-- Track A & Track B/C outputs -->\n'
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
        '<strong class="text-[var(--foreground)]">Empirical distributions, zero memorized wordlists.</strong> '
        'Compiled cross-linguistic priors (746 KB, SHA-256 verified) parameterize a freshly sampled <code class="font-mono text-[var(--code-foreground)]">OPEN</code> proto-root (<code class="font-mono">N00</code>) with opaque concept IDs, while <code class="font-mono">SeedHierarchy</code> isolates each causal track into independent SHA-256 random streams.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch1_html() -> str:
    ch = PART2_CHAPTERS[0]
    hood_exposure = _under_the_hood(
        "Exact Exposure-Normalization &amp; Dirichlet MLE Priors (Index Diachronica + BDPROTO)",
        (
            "<p>Across the <code>694</code> non-appendix cascades (<code>9,070</code> rules) in <em>Index Diachronica</em>, <code>229</code> cascades carry bound ancestor phoneme inventories covering <code>313</code> BIPA segments (<code>0</code> exposure anomalies). For each segment <em>s</em> with bound exposure <code>exp_c</code> and realized change count <code>chg_inv</code>, <code>SynthPhylo</code> shrinks mutability toward a conservative Empirical Bayes Beta(1, 5) prior:</p>"
            + _math_block(
                "w(s → t) = [(chg_inv + 1) / (exp_c + 6)] · [(cnt + 0.25) / (row_sum + 0.25·n_tgt)] · [1 + ln(1 + cnt)/(1 + ln(1 + eff_exp))]",
                "Transition weight equals empirical segment mutability × smoothed target probability × a mild log-frequency confidence boost.",
                "Core action: the first factor divides out how often <em>s</em> happened to exist in ancestor inventories, preventing common segments like /t/ or /k/ from dominating; the rest is Laplace smoothing and bounded sample-size damping.",
            )
            + "<p>For each family, rule-family propensities are drawn once at <code>N00</code> from <code>Dirichlet(0.5 · alpha_0)</code>, where <code>alpha_0</code> (total concentration <code>11.893</code> across <code>40</code> macro-families) puts highest baseline mass on Lenition (<code>3.42</code>), Deletion/Epenthesis (<code>2.03</code>), and Vowel Shift (<code>1.70</code>), and deep branches (<code>&ge; 0.8 ky</code>) drift via <code>Dirichlet(kappa_inh · theta_parent)</code> with <code>kappa_inh = 15.0 / max(0.5, duration_ky)</code>.</p>"
            + "<p><strong>Holdout Hygiene:</strong> Default priors cover the full cross-linguistic databases because evaluation runs exclusively on freshly sampled synthetic roots. When training external models intended for real-language benchmarks, <code>synthphylo build-priors --rebuild</code> supports <code>--holdout-clades</code> and <code>--holdout-datasets</code>.</p>"
        ),
    )

    hood_crn = _under_the_hood(
        "Stateless SHA-256 Common Random Numbers (SeedHierarchy) &amp; PresetName.OPEN Draws",
        (
            "<p>Every simulation subsystem (<code>tree</code>, <code>geography</code>, <code>priors</code>, <code>proto_lexicon</code>, <code>phonology</code>, <code>sound_change</code>, <code>prosody</code>, <code>morphology</code>, <code>lexical_replacement</code>, <code>borrowing</code>, <code>noise</code>, <code>oracle</code>) derives an independent <code>PCG64</code> generator by length-prefix encoding <code>(&quot;synthphylo-crn-v1&quot;, subsystem, branch_id, subkey)</code> through SHA-256 into 8 <code>uint32</code> words.</p>"
            "<p>Because stream seeding is stateless and order-independent, changing <code>NoiseLevel</code> from <code>sterile</code> to <code>light_default</code> (Track C) leaves the birth–death phylogeny, <code>N00</code> lexicon, and Track A vertical sound laws bit-for-bit identical—turning ablation experiments into paired comparisons rather than noisy Monte Carlo reruns.</p>"
        ),
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Why naive random rewriting makes reconstruction benchmarks impossible—and how SynthPhylo separates real cross-linguistic diachronic laws from lexical memory.",
        )
        + '<div class="space-y-4 text-sm text-[var(--foreground)] leading-relaxed max-w-3xl">\n'
        "  <p>Imagine testing a historical linguist—or an LLM—by drawing random IPA symbols and rewriting <code class=\"font-mono text-xs bg-[var(--secondary)] px-1.5 py-0.5 rounded\">p &gt; ʒ</code> with the same probability as <code class=\"font-mono text-xs bg-[var(--secondary)] px-1.5 py-0.5 rounded\">p &gt; b / V_V</code>. Reconstruction fails immediately, not because the solver is weak, but because you destroyed the phonetic asymmetry and typological structure that make the comparative method possible.</p>\n"
        "  <p><code>SynthPhylo v0.4</code> resolves the tension between <strong>diachronic naturalness</strong> and <strong>pretraining de-contamination</strong> with a clean split: it compiles typological transition probabilities from five empirical linguistic databases into a 746 KB SHA-256-verified prior bundle, then draws a completely novel proto-language (<code class=\"font-mono text-xs\">N00</code>) with opaque concept IDs (<code class=\"font-mono text-xs\">CONCEPT_001..100</code>) and a <code>3&times;</code> latent semantic pool (<code class=\"font-mono text-xs\">POOL_0001..0300</code>).</p>\n"
        "</div>\n"
        + _ch1_pipeline_svg()
        + '<div class="grid grid-cols-1 md:grid-cols-2 gap-3">\n'
        '  <div class="wt2-card wt2-reveal p-4 space-y-2">\n'
        '    <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Why Raw Rule Counts Mislead</div>\n'
        '    <p class="text-sm text-[var(--foreground)] leading-relaxed">In raw sound-change catalogs, <code class="font-mono text-xs">/t/</code> and <code class="font-mono text-xs">/k/</code> appear in thousands of rules mostly because almost every language inventory has <code class="font-mono text-xs">/t/</code> and <code class="font-mono text-xs">/k/</code>. By dividing observed changes by ancestor inventory exposure across <strong>229 bound-inventory cascades</strong>, <em>SynthPhylo</em> separates segment <em>prevalence</em> from segment <em>mutability</em>.</p>\n'
        "  </div>\n"
        '  <div class="wt2-card wt2-reveal p-4 space-y-2">\n'
        '    <div class="text-xs font-semibold uppercase tracking-wider text-[var(--chart-2)]">Dynamic OPEN Typological Blueprint</div>\n'
        '    <p class="text-sm text-[var(--foreground)] leading-relaxed">Under <code class="font-mono text-xs">PresetName.OPEN</code>, each seed draws its own consonant/vowel size from <em>BDPROTO</em>/<em>PHOIBLE</em> quantiles (median 20 C, 8 V), syllable complexity from <em>WALS 12A</em>, initial tone regime from <em>WALS 13A</em> (<code class="font-mono text-xs">58.3%</code> atonal, <code class="font-mono text-xs">25.0%</code> simple, <code class="font-mono text-xs">16.7%</code> complex), and morphology profile (<code class="font-mono text-xs">22%</code> isolating, <code class="font-mono text-xs">48%</code> agglutinative, <code class="font-mono text-xs">30%</code> fusional).</p>\n'
        "  </div>\n"
        "</div>\n"
        + '<div class="space-y-2.5">\n'
        + hood_exposure
        + hood_crn
        + "</div>\n"
        "</article>"
    )


def _ch2_html() -> str:
    ch = PART2_CHAPTERS[1]
    sandbox_1 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb1-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Micro-Sandbox 1</div>\n'
        '      <h3 id="wt2-sb1-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">The Isolation &amp; Contact Simulator</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Toggle a focal daughter (<code class="font-mono">L03</code>) between a crowded Mainland contact zone and an Icelandic-style Island jump, then scrub its branch duration.</p>\n'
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
        '      <div class="text-xs font-semibold text-[var(--muted-foreground)] mb-1">A. Time-Calibrated Tree (branch ticks = sound laws)</div>\n'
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

    hood_ou_clocks = _under_the_hood(
        "OU Diffusion, 4.5× Barrier Metric, Prestige Drift &amp; Bivariate Lognormal Clocks",
        (
            "<p><strong>1. Conditioned Birth–Death + Polytomies:</strong> Internal speciation times are drawn via exact reconstructed birth–death inverse-CDF sampling (default <code>12</code> leaves, crown depth <code>4.0 ky</code>, <code>&lambda; = 0.8</code>, <code>&mu; = 0.2</code>, <code>&delta; = 0.15 ky</code>). Two passes then collapse sub-<code>&delta;</code> edges and random internal edges (<code>p = 0.08</code>, max degree <code>4</code>) into realistic polytomies.</p>"
            "<p><strong>2. Bounded 2D OU &amp; Island Barrier Distance:</strong> Each lineage updates coordinate-wise around its anchor <code>(a_x, a_y)</code> via exact OU steps (<code>&theta; = 0.35</code>, <code>&sigma; = 1.2</code>, <code>dt &le; 0.05 ky</code>), radially reflected inside disk <code>R</code>. On a founder jump (<code>p = 0.12</code>, <code>+6.0</code> units), the daughter sets a new anchor and inherits a distinct <code>island_group</code>. Any cross-barrier pair has its effective distance inflated:</p>"
            + _math_block(
                "d_eff(i, j) = 4.5 · max(d_euclid, max(1.0, 0.5 · jump_dist))  ⇒  C_i(t) = Σ_{j≠i} exp(−d_eff² / 2·bw²)",
                "Crossing an island/mountain barrier multiplies Euclidean distance by 4.5, driving Gaussian contact density C_i(t) smoothly toward zero.",
                "Core action: d_eff enters a squared Gaussian kernel (bw = 2.5), so a 4.5× barrier cuts neighbor coupling by orders of magnitude without discontinuous hard thresholds.",
            )
            + "<p><strong>3. Isolation Rate Damping &amp; Bivariate Clocks:</strong> Integrating <code>s_i(t) = exp(&minus;C_i(t) / max(median_k C_k(t), floor))</code> along the branch gives mean isolation <code>s_bar &isin; [0, 1]</code>, shifting the clock log-mean downward: <code>loc_e = &mu;_0 &minus; &beta;_iso · s_bar</code> (default <code>&beta;_iso = 0.45</code>; <code>icelandic_isolate</code> uses <code>&beta;_iso = 0.95</code>). Phonological and lexical rates share correlation <code>&rho; = 0.30</code> (<code>&sigma;_clock = 0.35</code>), with piecewise sub-epochs for lexical rates on branches longer than <code>1.5 ky</code> and mean-preserving ingroup normalization. Meanwhile, 1D bounded OU prestige <code>P(t) &isin; [&minus;2.5, 2.5]</code> scales borrowing donor weights by <code>exp(0.85 · (P_D &minus; P_R))</code>.</p>"
        ),
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Lineages evolve over a conditioned birth–death phylogeny coupled to a 2D Ornstein–Uhlenbeck geography—explaining why isolated daughters stay conservative while central hubs converge.",
        )
        + '<div class="space-y-4 text-sm text-[var(--foreground)] leading-relaxed max-w-3xl">\n'
        "  <p>In real linguistic history, <strong>chronological time is not evolutionary time</strong>. Icelandic and Danish have diverged for roughly the same number of centuries since Old Norse, yet Icelandic morphology and consonant structure remained strikingly conservative while continental neighbors innovated rapidly through dense contact.</p>\n"
        "  <p><code>SynthPhylo v0.4</code> generates this asymmetry directly from spatial physics rather than hand-coded multipliers. As lineages wander over a bounded 2D disk via a mean-reverting <strong>Ornstein–Uhlenbeck (OU) process</strong>, occasional speciation events leap across a sea or mountain barrier (<code>4.5&times;</code> effective distance). High isolation damps the lognormal clock mean (<code class=\"font-mono text-xs\">loc_e = &mu;_0 &minus; &beta;_iso &middot; s_bar</code>), slowing both sound laws and lexical turnover while shielding the isolate from areal diffusion.</p>\n"
        "</div>\n"
        + sandbox_1
        + hood_ou_clocks
        + "</article>"
    )


def _ch3_four_tier_svg() -> str:
    """Render the Ch. 3 4-tier orthogonal WordForm diagram."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-3">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Four-tier orthogonal word graph for proto-form ka plus pa33 minus ti">\n'
        '    <svg viewBox="0 0 600 226" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Four orthogonal word tiers: SegSlot with boundaries, Morph ownership, ToneAuto Chao tone, and DerivedSyllable">\n'
        '      <!-- Tier labels on left -->\n'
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
        '      <!-- Tier 4: Syllables -->\n'
        '      <rect x="154" y="20" width="116" height="36" rx="6" fill="var(--content)" stroke="var(--chart-6)" stroke-width="1.5" />\n'
        '      <text x="212" y="42" text-anchor="middle" font-size="13" font-family="monospace" fill="var(--foreground)">σ₁ [k a]</text>\n'
        "\n"
        '      <rect x="302" y="20" width="124" height="36" rx="6" fill="var(--content)" stroke="var(--chart-6)" stroke-width="1.8" />\n'
        '      <text x="364" y="42" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--chart-6)">σ₂ [ˈp a ³³]</text>\n'
        "\n"
        '      <rect x="458" y="20" width="120" height="36" rx="6" fill="var(--content)" stroke="var(--chart-6)" stroke-width="1.5" />\n'
        '      <text x="518" y="42" text-anchor="middle" font-size="13" font-family="monospace" fill="var(--foreground)">σ₃ [t i]</text>\n'
        "\n"
        '      <!-- Tier 3: ToneAuto docking onto a4 (x=395) -->\n'
        '      <rect x="353" y="72" width="84" height="32" rx="16" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.8" />\n'
        '      <text x="395" y="93" text-anchor="middle" font-size="13" font-weight="700" fill="var(--chart-4)">M (³³)</text>\n'
        '      <path d="M 395 104 L 395 173" stroke="var(--chart-4)" stroke-width="2" stroke-dasharray="4 3" />\n'
        '      <circle cx="395" cy="175" r="3.5" fill="var(--chart-4)" />\n'
        '      <text x="446" y="93" font-size="12" fill="var(--muted-foreground)">Blocked by opaque +</text>\n'
        "\n"
        '      <!-- Tier 2: Morph ownership -->\n'
        '      <rect x="154" y="124" width="116" height="32" rx="6" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.5" />\n'
        '      <text x="212" y="144" text-anchor="middle" font-size="12" font-weight="600" fill="var(--chart-4)">compound_stem</text>\n'
        "\n"
        '      <rect x="302" y="124" width="124" height="32" rx="6" fill="var(--content)" stroke="var(--chart-1)" stroke-width="1.5" />\n'
        '      <text x="364" y="144" text-anchor="middle" font-size="12.5" font-weight="600" fill="var(--chart-1)">root</text>\n'
        "\n"
        '      <rect x="458" y="124" width="120" height="32" rx="6" fill="var(--content)" stroke="var(--chart-3)" stroke-width="1.5" />\n'
        '      <text x="518" y="144" text-anchor="middle" font-size="12.5" font-weight="600" fill="var(--chart-3)">suffix</text>\n'
        "\n"
        '      <!-- Tier 1: SegSlots & BoundarySlots -->\n'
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
        '<strong class="text-[var(--foreground)]">Four orthogonal tiers prevent string-munging bugs.</strong> '
        'Opaque <code class="font-mono">+</code> blocks resyllabification and tone spreading until a <code class="font-mono">FUSION</code> event erases it, whereas transparent <code class="font-mono">-</code> lets intervocalic lenition and onset maximization pass right through while keeping morpheme slices intact.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch3_tone_ctmc_svg() -> str:
    """Render the Ch. 3 Unified 3-State Tone/Prosody CTMC diagram."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-3">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Unified 3-state tone and prosody continuous-time Markov chain">\n'
        '    <svg viewBox="0 0 600 222" class="wt2-svg-wide h-auto select-none" role="img" aria-label="3-state CTMC between Atonal, Simple/Register, and Complex Contour tone systems">\n'
        "      <defs>\n"
        '        <marker id="wt2-t-fwd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-4)" />\n'
        "        </marker>\n"
        '        <marker id="wt2-t-rev" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">\n'
        '          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--chart-6)" />\n'
        "        </marker>\n"
        "      </defs>\n"
        '      <!-- Top gain arcs -->\n'
        '      <path d="M 86 84 Q 300 -10 514 84" fill="none" stroke="var(--chart-4)" stroke-width="1.8" marker-end="url(#wt2-t-fwd)" />\n'
        '      <text x="300" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="var(--chart-4)" style="paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round;">Coda-loss tonogenesis (high compression) · 0.036/ky</text>\n'
        '      <path d="M 148 92 Q 192 64 236 92" fill="none" stroke="var(--chart-4)" stroke-width="1.6" marker-end="url(#wt2-t-fwd)" />\n'
        '      <text x="192" y="62" text-anchor="middle" font-size="12" fill="var(--chart-4)" style="paint-order:stroke;stroke:var(--card);stroke-width:4px;">Registrogenesis</text>\n'
        '      <path d="M 364 92 Q 408 64 452 92" fill="none" stroke="var(--chart-4)" stroke-width="1.6" marker-end="url(#wt2-t-fwd)" />\n'
        '      <text x="408" y="62" text-anchor="middle" font-size="12" fill="var(--chart-4)" style="paint-order:stroke;stroke:var(--card);stroke-width:4px;">2° split · 0.075/ky</text>\n'
        "\n"
        '      <!-- 3 State Nodes -->\n'
        '      <rect x="16" y="88" width="136" height="54" rx="8" fill="var(--content)" stroke="var(--border)" stroke-width="1.8" />\n'
        '      <text x="84" y="111" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--foreground)">S0 · Atonal</text>\n'
        '      <text x="84" y="130" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">58.3% WALS 13A</text>\n'
        "\n"
        '      <rect x="232" y="88" width="136" height="54" rx="8" fill="var(--content)" stroke="var(--chart-4)" stroke-width="1.8" />\n'
        '      <text x="300" y="111" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--chart-4)">S1 · Simple</text>\n'
        '      <text x="300" y="130" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">25.0% · H/L &amp; sandhi</text>\n'
        "\n"
        '      <rect x="448" y="88" width="136" height="54" rx="8" fill="var(--content)" stroke="var(--chart-4)" stroke-width="2" />\n'
        '      <text x="516" y="111" text-anchor="middle" font-size="13.5" font-weight="700" fill="var(--chart-4)">S2 · Complex</text>\n'
        '      <text x="516" y="130" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">16.7% · 3–6 Chao</text>\n'
        "\n"
        '      <!-- Bottom loss arcs (paths drawn first so label stroke halos mask lines cleanly) -->\n'
        '      <path d="M 236 138 Q 192 164 148 138" fill="none" stroke="var(--chart-6)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#wt2-t-rev)" />\n'
        '      <path d="M 452 138 Q 408 164 364 138" fill="none" stroke="var(--chart-6)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#wt2-t-rev)" />\n'
        '      <path d="M 514 146 Q 300 232 86 146" fill="none" stroke="var(--chart-6)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#wt2-t-rev)" />\n'
        '      <text x="192" y="170" text-anchor="middle" font-size="12" fill="var(--chart-6)" style="paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round;">Tonoexodus → stress</text>\n'
        '      <text x="408" y="170" text-anchor="middle" font-size="12" fill="var(--chart-6)" style="paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round;">Merger (0.095/ky)</text>\n'
        '      <text x="300" y="210" text-anchor="middle" font-size="12" fill="var(--chart-6)" style="paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round;">Direct tone collapse → stress reanalysis (0.005/ky)</text>\n'
        "    </svg>\n"
        "  </div>\n"
        '  <figcaption class="text-xs text-[var(--muted-foreground)] leading-relaxed">'
        '<strong class="text-[var(--foreground)]">Stationary bidirectional prosody CTMC.</strong> '
        'Coda-loss tonogenesis and onset-voicing registrogenesis only fire when lexical preconditions (<code class="font-mono">ʔ/h</code> codas, voiced obstruent onsets, near-homophony compression) are met; tone mergers and <em>tonoexodus</em> balance gains so ~15–18% of atonal roots evolve de novo tone over 4 ky without runaway saturation.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch3_html() -> str:
    ch = PART2_CHAPTERS[2]
    sandbox_2 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb2-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Micro-Sandbox 2</div>\n'
        '      <h3 id="wt2-sb2-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">Chronological Divergent Branch Stepper</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Step a proto-etymon down two diverging sister branches across <code class="font-mono">t = 0.0 &rarr; 2.6 ky</code> and inspect all four word tiers plus typed <code class="font-mono">DerivationEdge</code> tags.</p>\n'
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

    hood_anti_pathology = _under_the_hood(
        "45/55 Granularity, Wedel Functional-Load Damping, Uniqueness-Point Erosion &amp; PHOIBLE Homeostasis",
        (
            "<p><strong>1. Natural-Class vs. Single-Phoneme Shifts (45/55):</strong> At each sound-law draw, <code>p_natural_class = 0.45</code> favors feature-algebraic or lifted series laws (e.g. <code>$VOICELESS_STOP &gt; $VOICED_STOP / V _ V</code>) while <code>0.55</code> draws segment-specific shifts. With probability <code>0.22</code>, a colliding target triggers a Martinet push-chain escape (<code>Y &gt; Z</code> executed immediately before <code>X &gt; Y</code>).</p>"
            "<p><strong>2. Wedel Functional-Load Merger Damping:</strong> Before admitting a merger <code>a &gt; b</code> into an existing inventory segment, <code>SynthPhylo</code> measures both realized minimal-pair homophony and distributional overlap:</p>"
            + _math_block(
                "FL(a, b) = 0.75 · min(1, collisions / min(W_a, W_b)) + 0.25 · (|E_a ∩ E_b| / min(|E_a|, |E_b|)) · 2√(p_a p_b)",
                "Functional load is 75% exact lexical minimal-pair collisions plus 25% shared phonological-environment overlap scaled by phoneme balance.",
                "Core action: candidate weight drops exponentially by exp(−wedel_k · 2.2 · FL) for conditioned mergers (or up to 4.0× for unconditioned mergers), blocking catastrophic lexicon-wide collapse.",
            )
            + "<p><strong>3. Uniqueness-Point Deletion &amp; Homeostasis:</strong> Over a prefix trie of active roots, deletion candidates score each affected word's redundant tail <code>r_UP(w) = max(0, L(w) &minus; u(w))</code> past its uniqueness prefix <code>u(w)</code> while penalizing homophony collisions; meanwhile <code>DELETION_EPENTHESIS</code> scales with mean length around <code>5.0</code> segments, and hard homeostasis clamps reject rules dropping inventories below <code>10 C / 3 V</code> or exceeding <code>65</code> segments.</p>"
        ),
    )

    hood_tone_areal = _under_the_hood(
        "Tone CTMC Hazards, 4-Pass Sandhi/OCP, Sprachbund Diffusion &amp; Linkage Waves",
        (
            "<p><strong>Tone CTMC Hazards:</strong> Lexical preconditions compute laryngeal coda fraction <code>g_coda</code>, voiced-obstruent onset fraction <code>g_ons</code>, and near-homophony compression <code>p_comp</code>. Atonal coda tonogenesis scales as <code>4.0 · 0.036 · g_coda · (0.20 + 0.80·p_comp) · m_stress · m_contact_gain · r_phon</code>, where absent stress amplifies tonogenesis (<code>m_stress = 1.35</code> vs. <code>0.55</code>) and tonal neighbors boost acquisition via <code>m_contact_gain = 1 + 0.8·&rho;_tonal</code>.</p>"
            "<p><strong>4-Pass Sandhi &amp; Floating Tones:</strong> After tonogenesis or TBU vowel deletion, <code>apply_intraword_tone_constraints</code> runs up to 3 fixed-point passes enforcing checked-syllable contour caps, <code>Cə-</code> minor presyllable neutrality, positional crowding limits, and Meeussen/right-dominant OCP dissimilation, while Goldsmith redocking (<code>REDOCK</code>) rescues stranded tones onto adjacent nuclei within the same <code>+</code>-delimited prosodic domain.</p>"
            "<p><strong>Sprachbund vs. Dialect-Continuum Linkage:</strong> Non-sister neighbors can diffuse an adapted sound rule within a <code>0.60 ky</code> lag (<code>p_areal &le; 0.45</code>), whereas sister branches still close in time (<code>&le; 0.35 ky</code> post-split) and space (<code>&le; 2.5</code> units) share linkage waves decaying exponentially in time and distance—producing authentic wave-model overlaps that confuse naive cladistics.</p>"
        ),
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Words are structured graphs—not flat strings—evolving under natural-class cascades, functional-load merger damping, length homeostasis, and bidirectional tonogenesis.",
        )
        + '<div class="space-y-4 text-sm text-[var(--foreground)] leading-relaxed max-w-3xl">\n'
        "  <p>Representing a word as a flat text string breaks historical phonology almost immediately: deleting a vowel silently destroys its tone, fusing a compound erases which stem owned which segments, and naive random deletions shrink words until half the dictionary is homophonous.</p>\n"
        "  <p><code>SynthPhylo v0.4</code> represents every lexeme as a <strong>four-tier graph</strong> and executes sound changes, <em>Haudricourt-style</em> coda-loss tonogenesis, onset registrogenesis, and <em>tonoexodus</em> under strict information-theoretic and typological guardrails.</p>\n"
        "</div>\n"
        + _ch3_four_tier_svg()
        + _ch3_tone_ctmc_svg()
        + sandbox_2
        + '<div class="space-y-2.5">\n'
        + hood_anti_pathology
        + hood_tone_areal
        + "</div>\n"
        "</article>"
    )


def _ch4_html() -> str:
    ch = PART2_CHAPTERS[3]
    sandbox_3 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb3-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Micro-Sandbox 3</div>\n'
        '      <h3 id="wt2-sb3-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">Early Loan vs. Late Loan Stratum Explorer</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Slide when donor <code class="font-mono">L02</code> transfers <code class="font-mono">*k i p a t s</code> into recipient <code class="font-mono">L03</code> (whose <code class="font-mono">max_coda = 1</code> forces epenthesis and whose sound laws fire at <code class="font-mono">1.6 ky</code> and <code class="font-mono">2.2 ky</code>).</p>\n'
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

    hood_morph = _under_the_hood(
        "v0.4 Variable-Cell Feature CTMCs, E–I Complexity Coupling &amp; Cell-Scaled Analogy",
        (
            "<p><strong>1. Variable-Cell Feature CTMCs:</strong> Non-isolating nouns and verbs evolve over compositional feature lattices (<code>NounFeatureState</code> up to <code>12</code> cells; <code>VerbFeatureState</code> up to <code>12</code> cells). Gain and loss hazards couple directly to Ackerman–Malouf E-complexity (<code>(cells &minus; 2)/6</code>) and I-complexity (<code>0.55·H_class/ln(3) + 0.45·min(1, allomorphy/0.40)</code>):</p>"
            + _math_block(
                "λ_gain ∝ exp(−0.90 · (0.95·I + 0.45·max(0, E − 0.8)))     λ_loss ∝ (1 + 0.63·I·max(0.25, E) + 0.50·E) · (1 + 1.6·homophony)",
                "High morphological complexity throttles new cell gains exponentially while accelerating loss—especially when sound change makes an oblique cell homophonous with the citation form.",
                "Core action: prevents runaway 20-cell artificial paradigms, triggers compact low-E class splits when I is low, and retires dropped cell IDs so lineages never re-mint a retired slot.",
            )
            + "<p><strong>2. Cell-Scaled Analogy &amp; Grammaticalization:</strong> Leveling pressure scales nonlinearly with paradigm size (<code>M_cells(k) = clip(((k&minus;1)/3)^1.15, 0.22, 3.20)</code>), while high-stability vocabulary (<code>&gamma; &le; 0.65</code>) resists leveling (<code>resistance &le; 0.15</code>), preserving irregular alternations in core items. Roughly <code>65%</code> of new affixes grammaticalize directly by eroding a live function or latent-pool donor stem into a valid 1-syllable exponent (<code>:gram_from=ETY_*</code>).</p>"
        ),
    )

    hood_contact = _under_the_hood(
        "ContacTrees Prestige-Asymmetric Borrowing, Marginal Phonologization &amp; Stratified Cognacy",
        (
            "<p>For each contemporaneous active donor-recipient pair <code>(D, R)</code> at slice <code>t</code>, donor selection multiplies the Gaussian spatial kernel by exponential prestige asymmetry: <code>w_donor = exp(&minus;d_eff² / 2·2.5²) · exp(0.85 · clip(P_D(t) &minus; P_R(t), &minus;2.5, 2.5))</code>. Per-concept rate couples into lexical replacement via competing risks (<code>shared_turnover_coupling = 0.70</code>) so high-borrowing concepts do not double-count turnover.</p>"
            "<p>Foreign phonemes either nativize to the closest live articulatory neighbor or enter as prestige-gated marginal loan phonemes (<code>p_imp = 0.18 · sigmoid(&Delta;P) · c_factor</code>), becoming promoted into the core inventory once attested in <code>&ge; 3</code> clean stems. Non-external loans with borrowability <code>&ge; 0.30</code> can relay up to <code>2</code> multi-hop <em>Wanderwort</em> transfers.</p>"
        ),
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Inflectional paradigms expand and collapse under E–I complexity balance, replaced words come from a co-evolving 3× latent pool, and borrowed stems carry phonotactic and chronological strata.",
        )
        + '<div class="grid grid-cols-1 lg:grid-cols-3 gap-3">\n'
        '  <div class="wt2-card wt2-reveal p-4 space-y-2">\n'
        '    <div class="text-xs font-semibold uppercase tracking-wider text-[var(--chart-3)]">1. v0.4 Dynamic Paradigms</div>\n'
        '    <p class="text-sm text-[var(--foreground)] leading-relaxed">Paradigms are no longer frozen templates. Parallel feature CTMCs gain and lose noun/verb cells across <strong>Isolating</strong>, <strong>Agglutinative</strong>, and <strong>Fusional</strong> profiles, grammaticalize lexical donors into affixes (<code>65%</code>), shift citation cells, and apply cell-scaled analogical leveling.</p>\n'
        "  </div>\n"
        '  <div class="wt2-card wt2-reveal p-4 space-y-2">\n'
        '    <div class="text-xs font-semibold uppercase tracking-wider text-[var(--chart-2)]">2. Why Replacements Look Native</div>\n'
        '    <p class="text-sm text-[var(--foreground)] leading-relaxed">A <code>3&times;</code> latent vocabulary (<code>POOL_0001..0300</code>) undergoes <strong>every branch sound law</strong> alongside the 100 core concepts. When a <em>CLICS³</em>-guided semantic shift promotes a pool word into <code>CONCEPT_014</code>, its segments obey 100% of that clade’s historical phonology instead of looking like alien noise.</p>\n'
        "  </div>\n"
        '  <div class="wt2-card wt2-reveal p-4 space-y-2">\n'
        '    <div class="text-xs font-semibold uppercase tracking-wider text-[var(--chart-4)]">3. ContacTrees &amp; Repair</div>\n'
        '    <p class="text-sm text-[var(--foreground)] leading-relaxed">Contemporaneous borrowing flows down prestige gradients, repairs illegal clusters (<code>75%</code> epenthesis / <code>25%</code> deletion), imports marginal loan phonemes, relays <em>Wanderwörter</em>, and separates early cryptic loans (<code>loan_age &ge; 0.35</code>) from late transparent loans.</p>\n'
        "  </div>\n"
        "</div>\n"
        + sandbox_3
        + '<div class="space-y-2.5">\n'
        + hood_morph
        + hood_contact
        + "</div>\n"
        "</article>"
    )


def _ch5_firewall_svg() -> str:
    """Render the Ch. 5 Blind CLDF vs Internal-Node Truth firewall schematic."""
    return (
        '<figure class="wt2-card wt2-reveal p-4 sm:p-5 space-y-3">\n'
        '  <div class="wt2-svg-scroll" role="region" tabindex="0" aria-label="Strict firewall between Blind CLDF Export and Ground-Truth Sidecars">\n'
        '    <svg viewBox="0 0 600 178" class="wt2-svg-wide h-auto select-none" role="img" aria-label="Firewall separating blind leaf-only CLDF wordlist from internal-node truth and Oracle sidecars">\n'
        '      <!-- Left: Blind CLDF (visible to solver) -->\n'
        '      <rect x="14" y="16" width="256" height="148" rx="8" fill="var(--content)" stroke="var(--chart-2)" stroke-width="1.8" />\n'
        '      <text x="28" y="39" font-size="13.5" font-weight="700" fill="var(--chart-2)">BLIND CLDF (Solver Sees)</text>\n'
        '      <text x="28" y="61" font-size="12.5" fill="var(--foreground)">• Leaf forms only (L01..L12)</text>\n'
        '      <text x="28" y="82" font-size="12.5" fill="var(--foreground)">• Lat/Lon, ISO, Glottocode stripped</text>\n'
        '      <text x="28" y="103" font-size="12.5" fill="var(--foreground)">• Opaque CONCEPT_NNN &amp; F_*</text>\n'
        '      <text x="28" y="124" font-size="12.5" fill="var(--foreground)">• SHA-256 shuffled COG_0001..</text>\n'
        '      <text x="28" y="145" font-size="12.5" fill="var(--foreground)">• T01 time tree (no rate leaks)</text>\n'
        "\n"
        '      <!-- Firewall barrier -->\n'
        '      <line x1="300" y1="12" x2="300" y2="166" stroke="var(--error)" stroke-width="2.5" stroke-dasharray="6 4" />\n'
        '      <rect x="275" y="72" width="50" height="28" rx="4" fill="var(--card)" stroke="var(--error)" stroke-width="1.4" />\n'
        '      <text x="300" y="90" text-anchor="middle" font-size="12" font-weight="700" fill="var(--error)">AUDIT</text>\n'
        "\n"
        '      <!-- Right: Quarantined Truth & Oracle -->\n'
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
        '<strong class="text-[var(--foreground)]">Zero metadata leakage by construction.</strong> '
        'The exported CLDF package omits geographic coordinates, Concepticon links, clock-scaled branch lengths, and loan flags—while <code class="font-mono">validate_bundle()</code> audits every ID and CSV column to ensure neither numeric ranks nor filenames leak evolutionary history.'
        "</figcaption>\n"
        "</figure>"
    )


def _ch5_html() -> str:
    ch = PART2_CHAPTERS[4]
    sandbox_4 = (
        '<section class="wt2-sandbox wt2-reveal p-4 sm:p-5 space-y-4" aria-labelledby="wt2-sb4-title">\n'
        '  <div class="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-[var(--card-border)]">\n'
        "    <div>\n"
        '      <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Micro-Sandbox 4</div>\n'
        '      <h3 id="wt2-sb4-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">The 4 Identifiability Ceilings</h3>\n'
        '      <p class="text-xs sm:text-sm text-[var(--muted-foreground)] mt-0.5">Select an ancestral reconstruction regime to see what comparative evidence uniquely resolves—and where information theory caps the exact upper bound.</p>\n'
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

    hood_noise = _under_the_hood(
        "Track C Perceptual Micro-Noise (2.5% Light Default vs. 8.0% Fieldwork Noisy) &amp; Blind CLDF Audit",
        (
            "<p>After Track A (vertical evolution) and Track B (borrowing) finish, Track C applies four calibrated noise channels using isolated <code>&quot;noise&quot;</code> CRN streams (never altering node inventories or marginal phoneme promotion):</p>"
            "<ul class='list-disc pl-5 space-y-1'>"
            "<li><strong>Lexical diffusion exceptions (<code>0.012</code>):</strong> skips non-tonogenesis rules inversely with <code>sqrt(stability_gamma)</code>, marking <code>EdgeTag.NOISE</code>.</li>"
            "<li><strong>Sporadic branch mutations:</strong> intra-morphemic adjacent metathesis or liquid dissimilation (75% priority when repeated liquids occur).</li>"
            "<li><strong>Leaf transcription slips:</strong> <code>25%</code> Chao pitch-digit shifts (<code>&plusmn;1</code>) and <code>75%</code> segmental substitutions sampled from inventory + Miller–Nicely perceptual neighbors weighted by <code>exp(&minus;8.0 · feature_distance)</code>, calibrated to <code>2.5%</code> total noisy leaf forms (<code>8.0%</code> in <code>fieldwork_noisy</code>).</li>"
            "<li><strong>Cognate lumping errors (<code>0.003</code>):</strong> occasional false cognate merges in <code>cognates.csv</code>, preserving Track A/B ground truth in sidecars.</li>"
            "</ul>"
        ),
    )

    hood_oracle = _under_the_hood(
        "Exact Mathematics of the 3-Level Identifiability Oracle (Level 0, I, II &amp; Paradigm Resolution)",
        (
            "<p>The Oracle evaluates every internal <code>(node_id, concept_id)</code> across <code>3</code> evidence regimes (<code>BLIND_SUBTREE_ONLY</code>, <code>BLIND_WITH_OUTGROUPS</code>, <code>ORACLE_COGNACY</code>) &times; <code>3</code> transcription views (<code>RAW_TOKENS</code>, <code>SEGMENTAL_ONLY</code>, <code>BOUNDARY_STRIPPED_RELABEL</code>) &times; <code>2</code> concept subsets (<code>18</code> slices total):</p>"
            "<ul class='list-disc pl-5 space-y-1'>"
            "<li><strong>Level 0 (Onomasiological):</strong> Exact unit-cost two-pass Fitch/Sankoff parsimony over leaf etymon sets detects <code>LEXICAL_ETYMON_TIE</code> and <code>parallel_semantic_shift_homoplasy</code>.</li>"
            "<li><strong>Level I (Counterfactual Cascade Replay):</strong> Substitutes every open candidate in <code>&Sigma;_cand(u)</code> (plus <code>&Oslash;</code> on zero-reflex slots and joint lost-trigger subsets up to size <code>4</code>) through the exact true regular cascade <code>F_reg</code>. Distinguishes <code>PAN_CLADE_MERGER</code> (<code>&ge; 2</code> candidates in proto-inventory <code>&Sigma;_u</code>) from <code>IDENTIFIABLE_UP_TO_RELABEL</code> (injective on <code>&Sigma;_u</code>), plus binary-root peripheral affix ties (<code>50/50</code>) when outgroups are absent.</li>"
            "<li><strong>Level II (Reference Reconstructors &amp; Calibration):</strong> Runs progressive BIPA-feature profile-DP MSA (<code>gap = 0.65</code>), two-pass Sankoff parsimony, and Leave-One-Word-Out empirical CTMC + Felsenstein pruning, alongside Hoenigswald split-free correspondence scores, <em>Index Diachronica</em> directional naturalness, B-Cubed F1, noise/loan ablation &Delta;NED, and an exact two-sided binomial calibration test on genuine symmetric merger ties.</li>"
            "<li><strong>Paradigm Resolution:</strong> Intersects counterfactual stem-slot fibers across cognate paradigm cells (<code>citation_only_fiber_size &rarr; with_paradigms_fiber_size</code>), quantifying exactly how oblique forms break citation-only final-devoicing mergers (<em>Sturtevant's Paradox</em>).</li>"
            "</ul>"
        ),
    )

    cta_card = (
        '<div class="wt2-cta-card wt2-reveal p-5 sm:p-6 space-y-4">\n'
        '  <div class="space-y-1.5">\n'
        '    <div class="text-xs font-semibold uppercase tracking-wider text-[var(--primary)]">Interactive Family Verification</div>\n'
        '    <h3 class="text-lg sm:text-xl font-bold text-[var(--foreground)]">Inspect Real Generated Worlds End-to-End</h3>\n'
        '    <p class="text-sm text-[var(--muted-foreground)] max-w-2xl leading-relaxed">Every mechanism in Chapters 01–05 leaves a complete, inspectable causal trace. Open the live Family Inspector to scrub 8 generated families across time, inspect 4-tier word derivations, compare paradigm cells, and audit the Exact Identifiability Oracle matrix.</p>\n'
        "  </div>\n"
        '  <div class="flex flex-wrap items-center gap-3">\n'
        '    <button type="button" data-wt-nav="inspector" class="wt2-btn-primary wt2-cta-btn">Explore 8 Generated Language Families Live in the Family Inspector →</button>\n'
        '    <button type="button" data-wt-nav="part-1" class="wt2-btn-secondary wt2-cta-btn">← Back to Part I: The Unsupervised LLM Harness</button>\n'
        "  </div>\n"
        "</div>"
    )

    return (
        f'<article id="{ch["id"]}" data-wt-chapter="{ch["id"]}" class="wt-chapter space-y-5">\n'
        + _chapter_header(
            ch,
            "Why noisy fieldwork and strict CLDF blinding meet an exact 3-level Identifiability Oracle—separating true reconstruction mistakes from information erased by history.",
        )
        + '<div class="space-y-4 text-sm text-[var(--foreground)] leading-relaxed max-w-3xl">\n'
        "  <p>Clean textbook trees hide a fundamental trap in comparative evaluation: if an unconditional merger (<code class=\"font-mono text-xs\">*q, *k &gt; k</code>) fired across every daughter before the first split, or if all witnesses replaced a root word, <strong>no reconstructor on Earth can recover the lost distinction from daughter forms alone</strong>.</p>\n"
        "  <p>Penalizing a model—human or neural—for missing a historically erased contrast conflates estimator error with information loss. So <code>SynthPhylo v0.4</code> pairs strict leaf-only blind CLDF export with a <strong>3-Level Exact Identifiability Oracle</strong> that replays the true sound-law cascade counterfactually to compute the exact Bayes ceiling on every ancestral slot.</p>\n"
        "</div>\n"
        + _ch5_firewall_svg()
        + sandbox_4
        + '<div class="space-y-2.5">\n'
        + hood_noise
        + hood_oracle
        + "</div>\n"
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

#wt2-root .wt2-math-box {
  background: var(--content);
  border: 1px solid var(--card-border);
  border-left: 3px solid var(--primary);
  border-radius: 0.5rem;
  padding: 0.75rem 0.9rem;
}

#wt2-root .wt2-svg-scroll {
  overflow-x: auto;
  overscroll-behavior-x: contain;
  -webkit-overflow-scrolling: touch;
  max-inline-size: 100%;
}

#wt2-root .wt2-svg-wide {
  min-width: 600px;
  width: 100%;
}

#wt2-root .wt2-svg-compact {
  min-width: 360px;
  width: 100%;
}

@media (min-width: 640px) {
  #wt2-root .wt2-svg-wide,
  #wt2-root .wt2-svg-compact {
    min-width: 0;
  }
}

/* Native <details> Under-the-Hood Accordions (no headings inside <summary>) */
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
  padding: 0.75rem 0.95rem 0.95rem;
  border-top: 1px solid var(--card-border);
}

#wt2-root .wt2-hood-body code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.9em;
  color: var(--code-foreground);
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
  padding: 0.45rem 0.8rem;
  border-radius: 0.5rem;
  font-size: 12.5px;
  font-weight: 600;
  border: 1px solid var(--border);
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

#wt2-root .wt2-seg-btn,
#wt2-root .wt2-step-pill,
#wt2-root .wt2-btn-secondary {
  background: var(--content);
  color: var(--foreground);
}

#wt2-root .wt2-seg-btn:hover,
#wt2-root .wt2-step-pill:hover,
#wt2-root .wt2-btn-secondary:hover {
  background: var(--accent);
}

#wt2-root .wt2-seg-btn.wt2-seg-active,
#wt2-root .wt2-step-pill.wt2-step-active,
#wt2-root .wt2-btn-primary {
  background: var(--primary);
  border-color: var(--primary);
  color: var(--primary-foreground);
}

#wt2-root .wt2-btn-primary:hover:not(:disabled) {
  opacity: 0.92;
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
  padding: 0.6rem 0.85rem;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--muted-foreground);
  background: transparent;
  border: 0;
  cursor: pointer;
}

#wt2-root .wt2-tab-btn:hover {
  color: var(--foreground);
}

#wt2-root .wt2-tab-btn[aria-selected="true"] {
  color: var(--primary);
}

#wt2-root .wt2-tab-btn[aria-selected="true"]::after {
  content: "";
  position: absolute;
  inset: auto 0 0;
  border-block-end: 3px solid var(--primary);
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
                    "note": "At proto-root N00, *k i . p a ʔ is atonal with penultimate stress and a final glottal stop coda ʔ that satisfies SynthPhylo's coda-tonogenesis precondition.",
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
                    "note": "Branch A executes a conditioned palatalization rule before front vowel /i/. Isolated Branch B stays conservative (isolation rate damping slows clock ticks).",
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
                    "note": "In Branch A, the unified prosody CTMC triggers Haudricourt coda-loss tonogenesis: *ʔ deletes while docking high Chao tone ⁵⁵ onto nucleus /a/ and opening σ₂. Branch B instead undergoes natural-class intervocalic lenition.",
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
                    "note": "Branch A undergoes intervocalic spirantization (leaving tʃ i v a⁵⁵). Branch B loses final *ʔ without tonogenesis and tightens max_coda from 1 to 0 via syllable grammar drift (PROSODY_SHIFT).",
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
                    "note": "At N00, compound *k a + p a³³ - t i holds three Morpheme IDs: opaque compound_stem [ka], root [pa³³], and transparent suffix [-ti].",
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
                    "note": "Branch A erases the opaque + boundary (EdgeTag.FUSION) while preserving distinct Morph slices. Branch B keeps + intact, so intervocalic lenition only crosses the transparent - affix boundary.",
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
                    "note": "Feeding order! Because + fused in Branch A, /p/ is now intervocalic inside one prosodic word and lenites (*p > b / V _ V). Branch B undergoes uniqueness-point final vowel syncope (*i > Ø / _ #).",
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
                    "note": "When Branch A deletes the root vowel /a/, ToneAuto ³³ is stranded and redocks leftward (EdgeTag.REDOCK) onto the fused stem vowel /a/. Branch B devoices final *-d > t.",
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
            "explanation": "East preserves unpalatalized /k/ while West preserves *p before coda loss; replaying F_reg over Σ_cand(N00) admits only *k i p a ʔ. Any reconstructor mistake here is genuine model error.",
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
            "explanation": "Because *p > f emptied /p/ across every leaf and /f/ was absent from Σ_N00, *p and *f stay bijectively distinct on Σ_N00. Under RAW_TOKENS it looks ambiguous, but BOUNDARY_STRIPPED_RELABEL credits structural contrast preservation.",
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
            "explanation": "At a binary root without an outgroup, West having -ni and East lacking it is strictly symmetric: West could have innovated -ni, or East could have lost it. Switching to BLIND_WITH_OUTGROUPS resolves the tie.",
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
            "explanation": "Both *q and *k existed in Σ_N00 and merged unconditionally to /k/ in every daughter. No statistical or human reconstructor can beat 50% here—so the Oracle logs the exact 50% ceiling instead of falsely penalizing the solver.",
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
  function esc(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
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
      // Exact SynthPhylo v0.4 formulas (GeographyRateConfig defaults: bw=2.5, barrier=4.5, beta_iso=0.45)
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
      // Median neighborhood density across mainland lineages ~ 1.05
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

      // Panel A: Mini-Phylogeny (viewBox 0 0 360 225)
      const xTip = 304;
      const xRoot = 34;
      const xL03Split = Math.max(76, xTip - dur * 57);
      const focalCol = m.isIsland ? 'var(--warning)' : 'var(--chart-2)';
      const nTicks = Math.max(1, Math.min(18, Math.round(m.expRules)));
      let tickLines = '';
      for (let i = 1; i <= nTicks; i++) {
        const tx = xL03Split + (i / (nTicks + 1)) * (xTip - xL03Split);
        tickLines += '<line x1="' + tx.toFixed(1) + '" y1="138" x2="' + tx.toFixed(1) + '" y2="150" stroke="' + focalCol + '" stroke-width="1.8" />';
      }
      const badgeX = Math.min(242, Math.max(82, xL03Split + 8));
      const contactArc = !m.isIsland
        ? '<path d="M 288 92 Q 302 118 288 144" fill="none" stroke="var(--chart-4)" stroke-width="1.8" stroke-dasharray="3 3" />' +
          '<text x="282" y="121" text-anchor="end" font-size="12" font-weight="600" fill="var(--chart-4)">diffusion</text>'
        : '<rect x="' + badgeX.toFixed(1) + '" y="114" width="112" height="20" rx="4" fill="var(--card)" stroke="var(--warning)" stroke-width="1" />' +
          '<text x="' + (badgeX + 56).toFixed(1) + '" y="128" text-anchor="middle" font-size="12" font-weight="600" fill="var(--warning)">Island jump</text>';

      treeSvg.innerHTML =
        '<text x="34" y="18" font-size="12" font-weight="600" fill="var(--muted-foreground)">t = 0 ky</text>' +
        '<text x="304" y="18" text-anchor="end" font-size="12" font-weight="600" fill="var(--muted-foreground)">t = 4.0 ky</text>' +
        '<line x1="34" y1="24" x2="304" y2="24" stroke="var(--border)" stroke-width="1" />' +
        '<!-- Ancestor backbone -->' +
        '<path d="M 34 114 L 74 114 L 74 68 L 154 68" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 74 114 L 74 166 L ' + xL03Split.toFixed(1) + ' 166" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 154 68 L 154 46 L 304 46" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 154 68 L 154 90 L 304 90" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M ' + xL03Split.toFixed(1) + ' 166 L ' + xL03Split.toFixed(1) + ' 194 L 304 194" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<!-- Focal L03 branch -->' +
        '<path d="M ' + xL03Split.toFixed(1) + ' 166 L ' + xL03Split.toFixed(1) + ' 144 L 304 144" fill="none" stroke="' + focalCol + '" stroke-width="3" ' + (m.isIsland ? 'stroke-dasharray="6 3"' : '') + ' />' +
        tickLines + contactArc +
        '<circle cx="34" cy="114" r="4" fill="var(--primary)" />' +
        '<text x="28" y="102" font-size="12" font-weight="700" fill="var(--primary)">N00</text>' +
        '<circle cx="' + xL03Split.toFixed(1) + '" cy="166" r="4" fill="var(--foreground)" />' +
        '<text x="312" y="50" font-size="12.5" fill="var(--muted-foreground)">L01</text>' +
        '<text x="312" y="94" font-size="12.5" fill="var(--muted-foreground)">L02</text>' +
        '<text x="312" y="148" font-size="13" font-weight="700" fill="' + focalCol + '">L03★</text>' +
        '<text x="312" y="198" font-size="12.5" fill="var(--muted-foreground)">L04</text>' +
        '<text x="34" y="216" font-size="12" fill="var(--muted-foreground)">Duration: ' + dur.toFixed(1) + ' ky · ~' + m.expRules.toFixed(1) + ' laws</text>';

      // Panel B: 2D OU Habitat Disk (viewBox 0 0 360 225)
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
          '<text x="234" y="176" font-size="12" font-weight="700" fill="var(--error)">4.5× sea/ridge</text>';

      mapSvg.innerHTML =
        '<circle cx="' + cx + '" cy="' + cy + '" r="' + R + '" fill="none" stroke="var(--border)" stroke-width="1.4" />' +
        '<circle cx="' + cx + '" cy="' + cy + '" r="' + Rmain + '" fill="none" stroke="var(--border)" stroke-width="1.1" stroke-dasharray="5 4" />' +
        '<text x="' + (cx - R + 6) + '" y="22" font-size="12" fill="var(--muted-foreground)">Bounded OU Disk (R)</text>' +
        halo + links +
        '<!-- Homeland & Mainland peers -->' +
        '<text x="' + cx + '" y="' + (cy + 5) + '" text-anchor="middle" font-size="14" font-weight="700" fill="var(--primary)">★</text>' +
        '<circle cx="126" cy="84" r="5" fill="var(--muted-foreground)" /><text x="108" y="80" font-size="12" fill="var(--muted-foreground)">L01</text>' +
        '<circle cx="176" cy="90" r="5" fill="var(--muted-foreground)" /><text x="184" y="88" font-size="12" fill="var(--muted-foreground)">L02</text>' +
        '<circle cx="132" cy="146" r="5" fill="var(--muted-foreground)" /><text x="106" y="160" font-size="12" fill="var(--muted-foreground)">L04</text>' +
        '<!-- Focal L03 -->' +
        '<circle cx="' + fx + '" cy="' + fy + '" r="7" fill="' + focalCol + '" stroke="var(--card)" stroke-width="2" />' +
        '<text x="' + (fx + (m.isIsland ? 0 : 12)) + '" y="' + (fy + (m.isIsland ? 24 : 5)) + '" text-anchor="' + (m.isIsland ? 'middle' : 'start') + '" font-size="13" font-weight="700" fill="' + focalCol + '">L03</text>';

      const kpis = [
        { label: 'Isolation Score (s̄)', val: m.isolation.toFixed(2), sub: m.isIsland ? 'Barrier isolate' : 'Dense contact' },
        { label: 'Clock Multiplier', val: m.rPhon.toFixed(2) + '×', sub: m.isIsland ? 'Icelandic preset: ' + m.rPhonIce.toFixed(2) + '×' : 'Accelerated mainland' },
        { label: 'Expected Sound Laws', val: m.expRules.toFixed(1), sub: 'Baseline 3.5 / ky × r_phon' },
        { label: 'Areal Diffusion / Turn.', val: (m.pAreal * 100).toFixed(1) + '% / ' + (m.lexTurn * 100).toFixed(0) + '%', sub: 'Sprachbund prob / lex drift' },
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
          ? 'Island Jump active: crossing a 4.5× barrier drops neighbor contact density C_i(t) near zero (s̄ = ' + m.isolation.toFixed(2) + '), damping the clock mean by exp(−β_iso·s̄) and blocking Sprachbund transfer even over ' + dur.toFixed(1) + ' ky.'
          : 'Mainland Contact active: overlapping Gaussian neighbors yield high contact density (' + m.contactFactor.toFixed(2) + '× median), keeping isolation low (s̄ = ' + m.isolation.toFixed(2) + ') and exposing L03 to areal sound diffusion (' + (m.pAreal * 100).toFixed(1) + '%) and borrowing.';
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
          '<span>' + esc((m.toks || []).join(' ')) + '</span>' +
          '</span>';
      }).join(' ');
    }

    function renderBranchCard(side) {
      const sylChips = (side.syllables || []).map(s =>
        '<span class="px-2 py-0.5 rounded bg-[var(--secondary)] text-xs font-mono text-[var(--foreground)]">' + esc(s) + '</span>'
      ).join(' ');
      return (
        '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3.5 space-y-2.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
        '    <span class="text-xs font-semibold text-[var(--muted-foreground)]">' + esc(side.branch) + '</span>' +
        '    <span class="wt2-edge-badge" style="border-color:' + side.edgeColor + ';color:' + side.edgeColor + '">' + esc(side.edge) + '</span>' +
        '  </div>' +
        '  <div class="text-lg font-mono font-bold text-[var(--foreground)]">' + esc(side.form) + '</div>' +
        '  <div class="text-xs font-mono text-[var(--code-foreground)]">' + esc(side.rule) + '</div>' +
        '  <div class="space-y-1.5 pt-1">' +
        '    <div class="text-xs text-[var(--muted-foreground)]">Tiers 1–3 (Segments, Morphs, ToneAuto):</div>' +
        '    <div class="flex flex-wrap items-center gap-1.5">' + renderMorphChips(side.morphs) + '</div>' +
        '    <div class="text-xs text-[var(--muted-foreground)] pt-1">Tier 4 (DerivedSyllables) &amp; Prosody: <strong class="text-[var(--foreground)]">' + esc(side.tone) + '</strong></div>' +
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
      noteEl.innerHTML = '<strong class="text-[var(--foreground)]">t = ' + esc(cur.t) + ':</strong> ' + esc(cur.note);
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
  // Sandbox 3: Early Loan vs. Late Loan Stratum Explorer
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
      const isCryptic = loanAge >= 0.35; // tLoan <= 2.08 ky
      const caughtPal = tLoan < 1.6;
      const caughtLen = tLoan < 2.2;

      if (valEl) valEl.textContent = tLoan.toFixed(1) + ' ky';
      slider.setAttribute('aria-valuetext', tLoan.toFixed(1) + ' thousand years');
      if (earlyBtn) earlyBtn.classList.toggle('wt2-seg-active', tLoan <= 1.5);
      if (lateBtn) lateBtn.classList.toggle('wt2-seg-active', tLoan >= 2.2);

      // Output leaf surface reflex
      const surface = (caughtPal ? 'tʃ i ' : 'k i ') + (caughtLen ? 'v a ' : 'p a ') + 't ə s';
      const stratumLabel = caughtPal
        ? 'Early Cryptic Stratum (looks native!)'
        : (caughtLen ? 'Middle Stratum (partial shift)' : 'Late Transparent Stratum');
      const stratumCol = isCryptic ? 'var(--warning)' : 'var(--chart-4)';

      // SVG timeline viewBox 0 0 580 166
      const x0 = 42;
      const x1 = 538;
      const xAt = t => x0 + (t / totalDepth) * (x1 - x0);
      const xLoan = xAt(tLoan);
      const xPal = xAt(1.6);
      const xCut = xAt(2.08);
      const xLen = xAt(2.2);

      svgEl.innerHTML =
        '<defs><marker id="wt2-sb3-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="' + stratumCol + '" /></marker></defs>' +
        '<!-- Shaded cryptic zone (t <= 2.08 ky) -->' +
        '<rect x="' + x0 + '" y="48" width="' + (xCut - x0).toFixed(1) + '" height="66" rx="4" fill="var(--warning)" fill-opacity="0.09" />' +
        '<text x="' + ((x0 + xCut) / 2).toFixed(1) + '" y="132" text-anchor="middle" font-size="12" font-weight="600" fill="var(--warning)">Cryptic Stratum (age ≥ 0.35)</text>' +
        '<text x="' + ((xCut + x1) / 2).toFixed(1) + '" y="132" text-anchor="middle" font-size="12" font-weight="600" fill="var(--chart-4)">Late Transparent (age &lt; 0.35)</text>' +
        '<!-- Recipient timeline spine -->' +
        '<line x1="' + x0 + '" y1="90" x2="' + x1 + '" y2="90" stroke="var(--foreground)" stroke-width="2.5" />' +
        '<circle cx="' + x0 + '" cy="90" r="4.5" fill="var(--primary)" /><text x="' + x0 + '" y="154" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">t=0.0</text>' +
        '<circle cx="' + x1 + '" cy="90" r="4.5" fill="var(--foreground)" /><text x="' + x1 + '" y="154" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">3.2 ky (L03)</text>' +
        '<!-- Moving loan injection arrow (drawn behind text halos) -->' +
        '<line x1="' + xLoan.toFixed(1) + '" y1="24" x2="' + xLoan.toFixed(1) + '" y2="83" stroke="' + stratumCol + '" stroke-width="2.5" stroke-dasharray="4 3" marker-end="url(#wt2-sb3-arr)" />' +
        '<!-- Sound law gates -->' +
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
        '  <div class="text-xs text-[var(--muted-foreground)]">Epenthesis (75% branch rule) inserts ə</div>' +
        '</div>' +
        '<div class="bg-[var(--content)] border rounded-lg p-3 space-y-1" style="border-color:' + stratumCol + '">' +
        '  <div class="text-xs font-semibold" style="color:' + stratumCol + '">3. Surface Reflex (L03)</div>' +
        '  <div class="text-base font-mono font-bold text-[var(--foreground)]">' + esc(surface) + '</div>' +
        '  <div class="text-xs text-[var(--muted-foreground)]">' + esc(stratumLabel) + '</div>' +
        '</div>';

      metaEl.innerHTML =
        '<div class="flex flex-wrap items-center gap-x-4 gap-y-1">' +
        '  <span><strong class="text-[var(--foreground)]">loan_age_fraction:</strong> <code class="font-mono">' + loanAge.toFixed(2) + '</code> (threshold 0.35)</span>' +
        '  <span><strong class="text-[var(--foreground)]">STRATIFIED Cognacy:</strong> <code class="font-mono">' + (isCryptic ? 'Lumped with donor etymon (cryptic)' : 'Separate ETY_LOAN_* set') + '</code></span>' +
        '  <span><strong class="text-[var(--foreground)]">Active Laws Applied:</strong> <code class="font-mono">' + (caughtPal ? 'Palatalization + Lenition' : (caughtLen ? 'Lenition only' : 'None (post-shift)')) + '</code></span>' +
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

      // Render Toy Tree SVG (viewBox 0 0 360 172)
      const leafYs = [24, 62, 110, 148];
      let leafSvg = '';
      c.leaves.forEach((lf, i) => {
        const y = leafYs[i];
        const yParent = i < 2 ? 43 : 129;
        leafSvg +=
          '<path d="M 152 ' + yParent + ' L 152 ' + y + ' L 204 ' + y + '" fill="none" stroke="var(--border)" stroke-width="1.8" />' +
          '<circle cx="204" cy="' + y + '" r="3.5" fill="var(--foreground)" />' +
          '<text x="212" y="' + (y + 4) + '" font-size="13" font-family="monospace" font-weight="700" fill="var(--foreground)">' + esc(lf.id + ': ' + lf.form) + '</text>';
      });

      svgEl.innerHTML =
        '<path d="M 106 86 L 126 86 L 126 43 L 152 43" fill="none" stroke="var(--border)" stroke-width="2" />' +
        '<path d="M 126 86 L 126 129 L 152 129" fill="none" stroke="var(--border)" stroke-width="2" />' +
        leafSvg +
        '<rect x="4" y="64" width="102" height="44" rx="6" fill="var(--card)" stroke="' + c.badgeColor + '" stroke-width="2" />' +
        '<text x="55" y="82" text-anchor="middle" font-size="12" font-weight="700" fill="' + c.badgeColor + '">' + esc(c.node) + '</text>' +
        '<text x="55" y="100" text-anchor="middle" font-size="13" font-family="monospace" font-weight="700" fill="var(--foreground)">' + esc(c.root) + '</text>' +
        '<text x="126" y="34" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">N01</text>' +
        '<text x="126" y="146" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">N02</text>';

      const fiberHtml = c.fiber.map(f =>
        '<span class="px-2 py-0.5 rounded font-mono text-xs font-bold border" style="border-color:' + c.badgeColor + ';color:' + c.badgeColor + '">' + esc(f) + '</span>'
      ).join(' ');

      detailEl.innerHTML =
        '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-lg p-3.5 space-y-2.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2">' +
        '    <span class="text-sm font-bold text-[var(--foreground)]">' + esc(c.title) + '</span>' +
        '    <span class="px-2 py-0.5 rounded text-xs font-mono font-bold border" style="border-color:' + c.badgeColor + ';color:' + c.badgeColor + '">' + esc(c.badge) + '</span>' +
        '  </div>' +
        '  <div class="text-xs text-[var(--muted-foreground)]">Oracle Mode: <code class="font-mono text-[var(--code-foreground)]">' + esc(c.mode) + '</code></div>' +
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
        '  <p class="text-xs text-[var(--foreground)] leading-relaxed">' + esc(c.explanation) + '</p>' +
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
