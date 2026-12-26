"""Contract, accessibility, theme-hygiene, QR-code, and CLI tests for the visual walkthroughs."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re

import pytest

from conlang_cognate_generation.cli import main as cli_main
from conlang_cognate_generation.golden import write_golden_fixture
from conlang_cognate_generation.viz import (
    DEFAULT_PUBLIC_WALKTHROUGH_URL,
    TAILWIND_SCRIPT_URL,
    encode_qr_matrix,
    get_part1_chapters,
    get_part2_chapters,
    render_qr_svg,
    render_walkthrough_html,
    write_walkthrough_html,
)


class _DOMStructureAuditor(HTMLParser):
    """Lightweight HTML5 structure & accessibility auditor."""

    _VOID_TAGS = frozenset(
        {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.stack: list[str] = []
        self.unbalanced: list[str] = []
        self.headings_in_summary: list[str] = []
        self.dialog_attrs: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        el_id = attr_map.get("id")
        if el_id:
            self.ids.append(el_id)
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6") and "summary" in self.stack:
            self.headings_in_summary.append(tag)
        if tag == "dialog":
            self.dialog_attrs.append(attr_map)
        if tag not in self._VOID_TAGS:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._VOID_TAGS:
            return
        if not self.stack or self.stack[-1] != tag:
            self.unbalanced.append(f"unexpected </{tag}> with stack tail {self.stack[-3:]}")
            if tag in self.stack:
                while self.stack and self.stack[-1] != tag:
                    self.stack.pop()
                if self.stack:
                    self.stack.pop()
            return
        self.stack.pop()


def test_part1_and_part2_chapter_contracts() -> None:
    p1 = get_part1_chapters()
    p2 = get_part2_chapters()
    assert [c["id"] for c in p1] == [f"wt1-ch{i}" for i in range(1, 6)]
    assert [c["id"] for c in p2] == [f"wt2-ch{i}" for i in range(1, 6)]
    for ch in [*p1, *p2]:
        assert ch["number"] in {"01", "02", "03", "04", "05"}
        assert ch["short_label"].strip()
        assert ch["title"].strip()


def test_qr_encoder_dimensions_and_finder_patterns() -> None:
    mat = encode_qr_matrix(DEFAULT_PUBLIC_WALKTHROUGH_URL)
    size = len(mat)
    assert size in {21, 25, 29, 33, 37, 41}
    assert all(len(row) == size for row in mat)
    # 7x7 top-left, top-right, bottom-left finder outer corners & centers are always dark
    for top, left in ((0, 0), (0, size - 7), (size - 7, 0)):
        assert mat[top][left] is True
        assert mat[top + 6][left + 6] is True
        assert mat[top + 3][left + 3] is True
        assert mat[top + 1][left + 1] is False

    svg = render_qr_svg(DEFAULT_PUBLIC_WALKTHROUGH_URL)
    assert svg.startswith("<svg ")
    assert 'role="img"' in svg
    assert "<path d=\"M" in svg

    with pytest.raises(ValueError, match="non-empty"):
        encode_qr_matrix("")


def test_walkthrough_html_structure_a11y_and_theme_hygiene() -> None:
    html_standalone = render_walkthrough_html(antigravity_ui=False)
    html_agy = render_walkthrough_html(antigravity_ui=True, inspector_href=None)

    for mode_name, doc in (("standalone", html_standalone), ("antigravity_ui", html_agy)):
        assert TAILWIND_SCRIPT_URL in doc, mode_name
        # Zero external CDN scripts other than the single allowlisted Tailwind script
        ext_srcs = re.findall(r'<script[^>]+src="([^"]+)"', doc)
        assert ext_srcs == [TAILWIND_SCRIPT_URL], (mode_name, ext_srcs)

        # Zero :root color fallback blocks & zero host-internal vscode/app tokens
        assert ":root" not in doc, mode_name
        assert "var(--vscode-" not in doc, mode_name
        assert "var(--app-" not in doc, mode_name

        # Both parts and all 10 chapters are present with unique DOM IDs
        auditor = _DOMStructureAuditor()
        auditor.feed(doc)
        assert not auditor.unbalanced, (mode_name, auditor.unbalanced[:5])
        assert not auditor.stack, (mode_name, auditor.stack)
        assert not auditor.headings_in_summary, (mode_name, auditor.headings_in_summary)

        duplicates = {el_id for el_id in auditor.ids if auditor.ids.count(el_id) > 1}
        assert not duplicates, (mode_name, sorted(duplicates))

        for i in range(1, 6):
            assert f"wt1-ch{i}" in auditor.ids
            assert f"wt2-ch{i}" in auditor.ids

        # Native modal <dialog> must have closedby="any" and must NOT set redundant role="dialog" / aria-modal
        assert len(auditor.dialog_attrs) >= 1
        qr_dialogs = [d for d in auditor.dialog_attrs if d.get("id") == "wt-qr-dialog"]
        assert len(qr_dialogs) == 1
        assert qr_dialogs[0].get("closedby") == "any"
        assert "role" not in qr_dialogs[0]
        assert "aria-modal" not in qr_dialogs[0]

    # Standalone mode injects theme fallback + toggle button; Antigravity UI mode omits both
    assert "__SYNTHPHYLO_STANDALONE__" in html_standalone
    assert 'id="wt-theme-btn"' in html_standalone
    assert 'id="wt-inspector-link"' in html_standalone

    assert "__SYNTHPHYLO_STANDALONE__" not in html_agy
    assert 'id="wt-theme-btn"' not in html_agy
    assert 'id="wt-inspector-link"' not in html_agy


def test_walkthrough_substantive_content_anchors() -> None:
    doc = render_walkthrough_html()
    # Part I anchors: Polynesian cognates, harness tools, B10b contamination metrics
    assert "summarize_correspondences" in doc
    assert "test_proto_assembly" in doc
    assert "polarize" in doc
    assert "34.6%" in doc
    assert "14.4%" in doc
    # Part II anchors: SynthPhylo v0.4 empirical priors, tone CTMC, pools, Identifiability Oracle
    assert "Index Diachronica" in doc
    assert "PHOIBLE" in doc
    assert "tonoexodus" in doc.lower()
    assert "Identifiability Oracle" in doc

    # Dynamic topbar scroll-margin-top (no conflicting 4.5rem override) & >=12px SVG font-size floor
    assert "var(--wt-topbar-h" in doc
    assert "scroll-margin-top: 4.5rem" not in doc
    svg_font_sizes = [float(v) for v in re.findall(r'font-size="([0-9]+(?:\.[0-9]+)?)"', doc)]
    assert svg_font_sizes and min(svg_font_sizes) >= 12.0, min(svg_font_sizes)

    # Coarse-pointer segment chips remain compact rather than inflating to 44x44 squares
    assert "button:not(.wt1-seg-btn)" in doc

    # Visual-first density contract: >=25 inline SVGs, zero consecutive <p> siblings, <=55 words per <p> in Part I & II
    svg_count = len(re.findall(r"<svg\b", doc))
    assert svg_count >= 25, svg_count
    assert not re.search(r"</p>\s*<p\b", doc)

    from conlang_cognate_generation.viz.walkthrough_generator import render_part2_html
    from conlang_cognate_generation.viz.walkthrough_harness import render_part1_html

    for label, part_html in (("part1", render_part1_html()), ("part2", render_part2_html())):
        paragraphs = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw_p)).strip()
            for raw_p in re.findall(r"<p\b[^>]*>([\s\S]*?)</p>", part_html)
        ]
        assert paragraphs, label
        for p_text in paragraphs:
            words = p_text.split()
            assert len(words) <= 55, (label, len(words), p_text)




def test_cli_walkthrough_and_inspector_backlink(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wt_out = tmp_path / "site" / "index.html"
    rc = cli_main(
        [
            "walkthrough",
            "--output",
            str(wt_out),
            "--inspector-href",
            "inspector.html",
            "--public-url",
            DEFAULT_PUBLIC_WALKTHROUGH_URL,
            "--json",
        ]
    )
    assert rc == 0
    wt_summary = json.loads(capsys.readouterr().out)
    assert wt_summary["command"] == "walkthrough"
    assert wt_summary["part1_chapters"] == 5
    assert wt_summary["part2_chapters"] == 5
    assert wt_out.is_file()
    assert 'href="inspector.html"' in wt_out.read_text(encoding="utf-8")

    # Verify write_walkthrough_html helper + inspect --walkthrough-href backlink
    direct_out = write_walkthrough_html(tmp_path / "direct.html", default_part="part-2", antigravity_ui=True)
    assert direct_out.is_file()

    gold = write_golden_fixture(tmp_path / "bundles", family_id="SYNTH_GOLDEN_001")
    insp_out = tmp_path / "site" / "inspector.html"
    rc_insp = cli_main(
        [
            "inspect",
            str(gold.bundle_root),
            "--output",
            str(insp_out),
            "--walkthrough-href",
            "./",
            "--json",
        ]
    )
    assert rc_insp == 0
    capsys.readouterr()
    insp_text = insp_out.read_text(encoding="utf-8")
    assert 'aria-label="Walkthrough navigation"' in insp_text
    assert 'href="./"' in insp_text
    assert 'class="sp-site-nav-btn"' in insp_text


def test_walkthrough_primary_nav_and_interactive_affordances() -> None:
    """Verify prominent primary site navigation, clickable SVG tool rail, and accordion cues."""
    doc = render_walkthrough_html(antigravity_ui=False, inspector_href="inspector.html")
    assert 'class="wt-primary-nav-btn"' in doc
    assert "wt1-svg-clickable" in doc
    assert 'data-wt1-rail="polarize" role="button" tabindex="0"' in doc
    assert ".wt1-details-summary::after" in doc
    assert ".wt2-hood-summary::after" in doc
    assert 'rel="icon"' in doc


def test_walkthrough_chao_tone_superscript_rendering(tmp_path: Path) -> None:
    """Verify Chao tones in walkthrough static SVGs and interactive JS sandboxes render as ASCII 1-5 superscripts."""
    import subprocess
    from conlang_cognate_generation.viz.walkthrough_generator import render_part2_js
    from conlang_cognate_generation.viz.walkthrough_harness import render_part1_js

    doc = render_walkthrough_html(antigravity_ui=True)
    assert ".chao-tone {" in doc
    assert ".chao-tone-svg {" in doc
    assert '"JetBrains Mono", "Noto Sans Mono", "DejaVu Sans Mono"' in doc
    assert '<tspan class="chao-tone-svg" dy="-0.36em">33</tspan>' in doc
    assert "³³" not in doc.split("<script>")[0]  # zero raw Chao ³³ in static HTML/SVG

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        p1_js = tmp_path / "wt_p1.js"
        p2_js = tmp_path / "wt_p2.js"
        p1_js.write_text(render_part1_js(), encoding="utf-8")
        p2_js.write_text(render_part2_js(), encoding="utf-8")

        harness = f"""
        const p1Src = read({str(p1_js)!r});
        const p2Src = read({str(p2_js)!r});
        new Function(p1Src);
        new Function(p2Src);

        // Execute Part II Sandboxes 2 & 4 with a minimal mock DOM and verify Chao tone rendering
        function mkEl(id) {{
          return {{
            id,
            dataset: {{}},
            style: {{ setProperty() {{}} }},
            classList: {{ toggle() {{}} }},
            attributes: {{}},
            listeners: {{}},
            innerHTML: '',
            textContent: '',
            disabled: false,
            value: '2.2',
            min: '0.5',
            max: '3.5',
            setAttribute(k, v) {{ this.attributes[k] = String(v); }},
            getAttribute(k) {{ return this.attributes[k] || null; }},
            addEventListener(ev, fn) {{ (this.listeners[ev] = this.listeners[ev] || []).push(fn); }},
            click() {{ (this.listeners.click || []).forEach(fn => fn()); }},
            focus() {{}},
          }};
        }}
        const els = {{
          '#wt2-sb2-preset-a': mkEl('wt2-sb2-preset-a'),
          '#wt2-sb2-preset-b': mkEl('wt2-sb2-preset-b'),
          '#wt2-sb2-prev': mkEl('wt2-sb2-prev'),
          '#wt2-sb2-next': mkEl('wt2-sb2-next'),
          '#wt2-sb2-stage': mkEl('wt2-sb2-stage'),
          '#wt2-sb2-note': mkEl('wt2-sb2-note'),
          '#wt2-sb4-tablist': mkEl('wt2-sb4-tablist'),
          '#wt2-sb4-panel': mkEl('wt2-sb4-panel'),
          '#wt2-sb4-svg': mkEl('wt2-sb4-svg'),
          '#wt2-sb4-detail': mkEl('wt2-sb4-detail'),
        }};
        const sb2Steps = [0, 1, 2, 3].map(i => {{ const e = mkEl('s' + i); e.setAttribute('data-sb2-step', String(i)); return e; }});
        const sb4Tabs = [0, 1, 2, 3].map(i => {{ const e = mkEl('t' + i); e.setAttribute('data-sb4-tab', String(i)); return e; }});
        const root = {{
          dataset: {{}},
          querySelector(sel) {{ return els[sel] || null; }},
          querySelectorAll(sel) {{
            if (sel === '[data-sb2-step]') return sb2Steps;
            if (sel === '[data-sb4-tab]') return sb4Tabs;
            return [];
          }},
        }};
        globalThis.document = {{
          readyState: 'complete',
          getElementById(id) {{ return id === 'wt2-root' ? root : null; }},
          addEventListener() {{}},
        }};
        eval(p2Src);

        // Step through both Sandbox 2 presets and verify <sup class="chao-tone"> with zero raw Chao digits
        for (const presetBtn of [els['#wt2-sb2-preset-a'], els['#wt2-sb2-preset-b']]) {{
          presetBtn.click();
          for (const stBtn of sb2Steps) {{
            stBtn.click();
            const combined = els['#wt2-sb2-stage'].innerHTML + ' ' + els['#wt2-sb2-note'].innerHTML;
            if (/[¹²³⁴⁵]/.test(combined.replace(/<[^>]+>/g, ' '))) {{
              throw new Error('Raw Chao tone leaked in Sandbox 2: ' + combined);
            }}
          }}
        }}
        // Confirm preset-a step 2 has <sup class="chao-tone">55</sup> and preset-b step 0 has <sup class="chao-tone">33</sup>
        els['#wt2-sb2-preset-a'].click();
        sb2Steps[2].click();
        if (!els['#wt2-sb2-stage'].innerHTML.includes('<sup class="chao-tone">55</sup>')) {{
          throw new Error('Sandbox 2 tonogenesis missing <sup class="chao-tone">55</sup>');
        }}
        els['#wt2-sb2-preset-b'].click();
        sb2Steps[0].click();
        if (!els['#wt2-sb2-stage'].innerHTML.includes('<sup class="chao-tone">33</sup>')) {{
          throw new Error('Sandbox 2 fusion missing <sup class="chao-tone">33</sup>');
        }}

        // Step through Sandbox 4 tabs and verify SVG <tspan class="chao-tone-svg">
        sb4Tabs[0].click();
        const sb4Svg = els['#wt2-sb4-svg'].innerHTML;
        if (!sb4Svg.includes('<tspan class="chao-tone-svg" dy="-0.36em">55</tspan>')) {{
          throw new Error('Sandbox 4 SVG missing chao-tone-svg tspan: ' + sb4Svg);
        }}
        if (/[¹²³⁴⁵]/.test(sb4Svg.replace(/<[^>]+>/g, ' '))) {{
          throw new Error('Raw Chao tone leaked in Sandbox 4 SVG: ' + sb4Svg);
        }}
        print('OK_WT_CHAO_JSC');
        """
        res = subprocess.run([str(jsc), "-e", harness], capture_output=True, text=True)
        assert res.returncode == 0, f"Walkthrough JSC Chao audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_WT_CHAO_JSC" in res.stdout


