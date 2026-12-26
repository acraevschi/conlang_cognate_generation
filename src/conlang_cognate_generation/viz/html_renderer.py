"""Self-contained interactive HTML renderer for the SynthPhylo Language Family Inspector.

Zero external CDN dependencies except Antigravity's allowlisted Tailwind CSS
script (``https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js``) and
strictly zero ``matplotlib`` / ``PIL`` / ``lingpy`` / ``scipy`` Python runtime
dependencies.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import gzip
import html
import json
from pathlib import Path
from typing import Any

from conlang_cognate_generation.viz.bundle_extractor import (
    INSPECTOR_SCHEMA_VERSION,
    extract_multi_family_payload,
)
from conlang_cognate_generation.viz.reconstruction_renderer import _RECON_TAB_JS

TAILWIND_SCRIPT_URL = "https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"
_INLINE_JSON_THRESHOLD_BYTES = 450_000


def _normalize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Accept either a multi-family payload or a single-family payload."""
    if "families" in payload and isinstance(payload["families"], list):
        if not payload["families"]:
            raise ValueError("Inspector payload 'families' list must not be empty")
        return {
            "schema_version": str(payload.get("schema_version") or INSPECTOR_SCHEMA_VERSION),
            "families": list(payload["families"]),
        }
    if "family_id" in payload:
        return {
            "schema_version": str(payload.get("schema_version") or INSPECTOR_SCHEMA_VERSION),
            "families": [dict(payload)],
        }
    raise ValueError("Payload must contain either 'families' list or a single family ('family_id')")


def _serialize_embedded_payload(normalized: Mapping[str, Any]) -> str:
    """Embed compact JSON directly (small payloads) or gzip+base64 (large multi-family payloads)."""
    raw_str = json.dumps(normalized, separators=(",", ":"), ensure_ascii=False)
    raw_bytes = raw_str.encode("utf-8")
    if len(raw_bytes) <= _INLINE_JSON_THRESHOLD_BYTES:
        safe_json = (
            raw_str.replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )
        return f'<script id="synthphylo-payload" type="application/json">{safe_json}</script>'
    gz_b64 = base64.b64encode(gzip.compress(raw_bytes, compresslevel=9)).decode("ascii")
    return f'<script id="synthphylo-payload-gz" type="application/octet-stream">{gz_b64}</script>'


_STANDALONE_THEME_FALLBACK_JS = r"""
(function applyStandaloneThemeFallback() {
  const root = document.documentElement;
  const DARK_TOKENS = {
    '--background': '#0f1117',
    '--content': '#141720',
    '--card': '#181c26',
    '--sidebar': '#13161f',
    '--border': '#2a3040',
    '--card-border': '#262c3b',
    '--foreground': '#e6eaf2',
    '--muted-foreground': '#9aa3b5',
    '--placeholder': '#6f788a',
    '--code-foreground': '#cbd5f5',
    '--primary': '#60a5fa',
    '--primary-foreground': '#0b1220',
    '--secondary': '#232938',
    '--secondary-foreground': '#dde3f0',
    '--accent': '#263248',
    '--link': '#7dd3fc',
    '--success': '#34d399',
    '--warning': '#fbbf24',
    '--error': '#f87171',
    '--chart-1': '#60a5fa',
    '--chart-2': '#34d399',
    '--chart-3': '#f59e0b',
    '--chart-4': '#c084fc',
    '--chart-5': '#f472b6',
    '--chart-6': '#2dd4bf'
  };
  const LIGHT_TOKENS = {
    '--background': '#f8fafc',
    '--content': '#ffffff',
    '--card': '#ffffff',
    '--sidebar': '#f1f5f9',
    '--border': '#cbd5e1',
    '--card-border': '#e2e8f0',
    '--foreground': '#0f172a',
    '--muted-foreground': '#475569',
    '--placeholder': '#64748b',
    '--code-foreground': '#1e293b',
    '--primary': '#1d4ed8',
    '--primary-foreground': '#ffffff',
    '--secondary': '#e2e8f0',
    '--secondary-foreground': '#0f172a',
    '--accent': '#eff6ff',
    '--link': '#1d4ed8',
    '--success': '#15803d',
    '--warning': '#b45309',
    '--error': '#b91c1c',
    '--chart-1': '#1d4ed8',
    '--chart-2': '#0f766e',
    '--chart-3': '#b45309',
    '--chart-4': '#7e22ce',
    '--chart-5': '#be185d',
    '--chart-6': '#0369a1'
  };

  function readSavedTheme() {
    try {
      const saved = window.localStorage ? window.localStorage.getItem('synthphylo-theme') : null;
      return (saved === 'dark' || saved === 'light') ? saved : null;
    } catch (_) {
      return null;
    }
  }

  function saveTheme(mode) {
    try {
      if (window.localStorage) window.localStorage.setItem('synthphylo-theme', mode);
    } catch (_) {}
  }

  function systemPrefersDark() {
    return Boolean(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }

  function setTheme(mode, persist, dispatchEvt) {
    const normalized = mode === 'dark' ? 'dark' : 'light';
    const tokens = normalized === 'dark' ? DARK_TOKENS : LIGHT_TOKENS;
    for (const [k, v] of Object.entries(tokens)) {
      root.style.setProperty(k, v);
    }
    root.style.colorScheme = normalized;
    if (typeof root.setAttribute === 'function') {
      root.setAttribute('data-sp-theme', normalized);
    }
    if (persist) saveTheme(normalized);
    if (dispatchEvt && typeof window.dispatchEvent === 'function' && typeof Event === 'function') {
      try {
        window.dispatchEvent(new Event('themechange'));
      } catch (_) {}
    }
    return normalized;
  }

  window.__SYNTHPHYLO_STANDALONE__ = true;
  window.__setSynthPhyloTheme = function __setSynthPhyloTheme(mode) {
    return setTheme(mode, true, true);
  };

  const computed = typeof getComputedStyle === 'function' ? getComputedStyle(root) : null;
  const hostHasTokens = computed && computed.getPropertyValue('--background').trim() !== '';
  if (!hostHasTokens) {
    const initialMode = readSavedTheme() || (systemPrefersDark() ? 'dark' : 'light');
    setTheme(initialMode, false, false);
  }

  if (window.matchMedia) {
    try {
      const mq = window.matchMedia('(prefers-color-scheme: dark)');
      const onMediaChange = ev => {
        if (!readSavedTheme()) {
          setTheme(ev.matches ? 'dark' : 'light', false, true);
        }
      };
      if (typeof mq.addEventListener === 'function') {
        mq.addEventListener('change', onMediaChange);
      } else if (typeof mq.addListener === 'function') {
        mq.addListener(onMediaChange);
      }
    } catch (_) {}
  }
})();
"""


_RESPONSIVE_CSS = r"""
<style id="sp-responsive-css">
  #sp-shell {
    padding-top: max(0.75rem, env(safe-area-inset-top, 0px));
    padding-left: max(0.75rem, env(safe-area-inset-left, 0px));
    padding-right: max(0.75rem, env(safe-area-inset-right, 0px));
    padding-bottom: max(1rem, env(safe-area-inset-bottom, 0px));
  }
  @media (min-width: 1280px) {
    #sp-shell {
      padding-left: max(1.5rem, env(safe-area-inset-left, 0px));
      padding-right: max(1.5rem, env(safe-area-inset-right, 0px));
    }
  }
  h1, h2, h3 { text-wrap: balance; }
  p, li { text-wrap: pretty; }
  body { overflow-wrap: break-word; }
  img, video { max-inline-size: 100%; block-size: auto; }
  :where(a, code) { overflow-wrap: anywhere; }

  #sp-geo-wrap {
    touch-action: none;
  }
  #sp-phylo-jump-bar {
    bottom: max(0.5rem, env(safe-area-inset-bottom, 0px));
  }

  .sp-tablist {
    display: flex;
    flex-wrap: nowrap;
    gap: 0.35rem;
    padding-top: 0.25rem;
    overflow-x: auto;
    scroll-snap-type: inline proximity;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
  }
  .sp-tablist::-webkit-scrollbar {
    display: none;
  }
  .sp-tablist [role="tab"] {
    position: relative;
    flex: none;
    scroll-snap-align: start;
    white-space: nowrap;
    cursor: pointer;
    border-radius: 0.5rem 0.5rem 0 0;
    border: 1px solid var(--border);
    border-bottom: none;
    background: var(--content);
    color: var(--foreground);
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
  }
  .sp-tablist [role="tab"]:hover {
    background: var(--accent);
    color: var(--primary);
    border-color: color-mix(in srgb, var(--primary) 45%, var(--border));
  }
  .sp-tablist [role="tab"][aria-selected="true"] {
    color: var(--primary);
    background: color-mix(in srgb, var(--primary) 12%, var(--card));
    border-color: var(--primary);
    font-weight: 700;
  }
  .sp-tablist [role="tab"][aria-selected="true"]::after {
    content: "";
    position: absolute;
    inset: auto 0 0;
    border-block-end: 3px solid var(--primary);
  }

  /* Unmistakable interactive affordances across Inspector */
  #sp-shell :where(button:not(:disabled), select, summary, a[href], label:has(input[type="checkbox"], input[type="file"])) {
    cursor: pointer;
  }
  #sp-shell :where(button, [role="tab"], select, input, summary, a[href], [tabindex="0"]):focus-visible {
    outline: 2px solid var(--primary);
    outline-offset: 2px;
  }
  .sp-site-nav-group {
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.25rem;
    padding: 0.2rem;
    border-radius: 0.6rem;
    background: var(--content);
    border: 1px solid var(--border);
    max-width: 100%;
  }
  .sp-site-nav-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.38rem 0.78rem;
    border-radius: 0.45rem;
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.2;
    color: var(--primary);
    background: color-mix(in srgb, var(--primary) 12%, var(--card));
    border: 1.5px solid var(--primary);
    text-decoration: none;
    white-space: nowrap;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06);
    transition: background-color 0.15s ease, color 0.15s ease, transform 0.12s ease;
  }
  .sp-site-nav-btn:hover {
    background: var(--primary);
    color: var(--primary-foreground);
  }
  .sp-site-nav-active {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.38rem 0.78rem;
    border-radius: 0.45rem;
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.2;
    color: var(--primary-foreground);
    background: var(--primary);
    border: 1px solid var(--primary);
    white-space: nowrap;
    user-select: none;
  }
  .sp-fam-btn {
    display: inline-flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.05rem;
    padding: 0.32rem 0.65rem;
    border-radius: 0.5rem;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--foreground);
    text-align: left;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease, transform 0.12s ease, box-shadow 0.14s ease;
  }
  .sp-fam-btn:hover {
    background: var(--accent);
    border-color: var(--primary);
  }
  .sp-fam-btn[aria-pressed="true"] {
    background: var(--primary);
    color: var(--primary-foreground);
    border-color: var(--primary);
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.18);
  }
  .sp-hint-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--muted-foreground);
    white-space: nowrap;
    user-select: none;
  }
  .sp-hint-pill::before {
    content: "·";
    color: var(--border);
    font-weight: 700;
    margin-right: 0.1rem;
  }
  .sp-btn {
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease, transform 0.12s ease;
  }
  .sp-btn:hover:not(:disabled) {
    border-color: var(--primary);
  }
  .sp-ora-cell-btn {
    cursor: pointer;
    background: var(--content);
    transition: background-color 0.12s ease, transform 0.1s ease, box-shadow 0.12s ease;
  }
  .sp-ora-cell-btn:hover {
    background: var(--accent);
    box-shadow: 0 0 0 1.5px var(--primary);
  }
  .sp-branch-grp,
  .sp-node-grp,
  .sp-geo-grp {
    cursor: pointer;
  }
  .sp-branch-grp:hover .sp-branch-vis {
    stroke: var(--primary);
    opacity: 1;
    stroke-width: 4.2;
  }
  .sp-node-grp:hover .sp-node-vis {
    stroke: var(--primary);
    stroke-width: 2.8;
  }
  .sp-node-grp:hover .sp-node-lbl {
    fill: var(--primary);
    font-weight: 700;
  }
  .sp-geo-grp:hover .sp-geo-vis {
    stroke: var(--primary);
    stroke-width: 2.6;
  }
  @media (prefers-reduced-motion: no-preference) {
    .sp-site-nav-btn:hover,
    .sp-fam-btn:hover,
    .sp-btn:hover:not(:disabled) {
      transform: translateY(-1px);
    }
  }

  .sp-hscroll {
    display: flex;
    flex-wrap: nowrap;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
  }
  .sp-hscroll::-webkit-scrollbar {
    display: none;
  }
  @media (min-width: 640px) {
    .sp-hscroll {
      flex-wrap: wrap;
      overflow-x: visible;
    }
  }

  .sp-table-scroll {
    overflow: auto;
    max-inline-size: 100%;
    max-block-size: min(640px, 72dvh);
    -webkit-overflow-scrolling: touch;
  }
  .sp-sticky-table {
    border-collapse: separate;
    border-spacing: 0;
  }
  .sp-sticky-table thead tr > th {
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: var(--card);
    border-bottom: 1px solid var(--border);
  }
  .sp-sticky-table tbody tr > td {
    border-bottom: 1px solid var(--card-border);
  }
  .sp-sticky-table.sp-has-sticky-col tbody td:first-child,
  .sp-sticky-table.sp-has-sticky-col thead th:first-child {
    position: sticky;
    inset-inline-start: 0;
    background: var(--card);
  }
  .sp-sticky-table.sp-has-sticky-col tbody td:first-child {
    z-index: 1;
  }
  .sp-sticky-table.sp-has-sticky-col thead th:first-child {
    z-index: 3;
  }
  .sp-sticky-table tbody tr.sp-row-active > td,
  .sp-sticky-table.sp-has-sticky-col tbody tr.sp-row-active > td:first-child {
    background: var(--accent);
  }
  .sp-sticky-table tbody tr.sp-row-hoverable:hover > td,
  .sp-sticky-table.sp-has-sticky-col tbody tr.sp-row-hoverable:hover > td:first-child {
    background: var(--accent);
  }
  .sp-sticky-table.sp-has-sticky-col tbody tr.sp-row-ancestor > td:first-child {
    box-shadow: inset 3px 0 0 var(--primary);
  }

  @media (max-width: 639px) {
    #sp-shell select,
    #sp-shell input[type="text"],
    #sp-shell input[type="search"] {
      font-size: 16px;
    }
  }

  @media (pointer: coarse) {
    #sp-shell :where(
      button,
      [role="tab"],
      select,
      input[type="text"],
      input[type="search"],
      input[type="range"],
      label:has(input[type="checkbox"], input[type="file"])
    ) {
      min-block-size: 44px;
      min-inline-size: 44px;
    }
    #sp-shell label:has(input[type="checkbox"], input[type="file"]) {
      display: inline-flex;
      align-items: center;
    }
  }

  /* Unicode- & IPA-safe monospace stack and semantic Chao tone superscripts */
  #sp-shell .font-mono,
  #sp-shell code {
    font-family: "JetBrains Mono", "Noto Sans Mono", "DejaVu Sans Mono", "Source Code Pro", "Consolas", "Liberation Mono", ui-monospace, monospace;
  }
  .chao-tone {
    font-size: 0.72em;
    line-height: 0;
    position: relative;
    vertical-align: baseline;
    top: -0.42em;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    letter-spacing: -0.02em;
    margin-inline-start: 0.02em;
    margin-inline-end: 0.05em;
  }
  .chao-tone-svg {
    font-size: 0.75em;
    font-weight: 600;
  }
</style>
"""


_APP_SCRIPT_JS = r"""
(function () {
  'use strict';

  const state = {
    families: [],
    familyIdx: 0,
    tab: 'phylo',
    presentationMode: false,
    // Tab 1
    selectedNodeId: null,
    selectedBranchId: null,
    showLoanArcs: true,
    timeKy: 0,
    playing: false,
    playTimer: null,
    mapExpanded: false,
    geoViewMode: 'fit',
    geoZoom: 1.0,
    geoPanX: 0.0,
    geoPanY: 0.0,
    // Tab 2
    conceptSearch: '',
    conceptFilter: 'all',
    selectedConceptId: null,
    showGroundTruth: false,
    showTechIds: false,
    traceTargetNodeId: null,
    // Tab 3
    paradigmConceptId: null,
    // Tab 4
    oracleRegime: 'blind_observed__with_outgroups',
    oracleView: 'raw_tokens',
    oracleSubset: 'all_concepts',
    oracleSelectedKey: null,
    // Tab 5 (Reconstruction)
    reconRunIdx: 0,
    reconSubView: 'all',
    reconSelectedGtBranch: null,
    reconSelectedModelBranch: null,
    reconConceptSearch: '',
    reconConceptFilter: 'all',
    reconSelectedConceptId: null,
    // Mobile & responsive state
    mobileHeaderOpen: false,
    mobilePhyloView: 'both',
    mobileTreeFit: false,
    mobileConceptPane: 'forms',
    mobileFiltersOpen: false,
    tabUserChanged: false
  };

  const CHAO_DIGIT_MAP = { '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5' };

  function esc(str) {
    if (str === null || str === undefined) return '';
    return String(str)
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

  function cssVar(name, fallback) {
    const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return val || fallback || 'currentColor';
  }

  function pct(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
    return (Number(val) * 100).toFixed(1) + '%';
  }

  function fmtNum(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
    return Number(val).toFixed(digits === undefined ? 2 : digits);
  }

  function curFam() {
    return state.families[state.familyIdx] || null;
  }

  // -------------------------------------------------------------------------
  // Historical-Linguistics Humanization Helpers
  // -------------------------------------------------------------------------
  function titleFromCode(code) {
    return String(code || '')
      .replace(/__/g, ' · ')
      .replace(/_/g, ' ')
      .replace(/\b\w/g, ch => ch.toUpperCase());
  }

  function humanPreset(preset) {
    const map = {
      open: 'Open Dynamic Typology',
      standard: 'Standard Agglutinative',
      tonal_sinosphere: 'Tonal (Sinosphere-like)',
      fusional_paradigmatic: 'Fusional Paradigms',
      high_contact_sprachbund: 'Sprachbund (High Contact)',
      sprachbund: 'Sprachbund (High Contact)',
      icelandic_isolate: 'Isolated Clades',
      isolate: 'Isolated Clades',
      golden_fixture: 'Golden Reference Fixture'
    };
    const key = String(preset || '').toLowerCase();
    return map[key] || titleFromCode(preset || 'unknown');
  }

  function humanMorphology(profile) {
    const map = {
      agglutinative: 'Agglutinative',
      isolating: 'Isolating',
      fusional: 'Fusional',
      unknown: 'Unspecified'
    };
    const key = String(profile || '').toLowerCase();
    return map[key] || titleFromCode(profile || 'unspecified');
  }

  function humanToneMetaLabel(key, val) {
    const k = String(key || '').toLowerCase();
    const v = String(val || '').toLowerCase();
    const maps = {
      tone_regime: {
        atonal: 'Non-tonal',
        simple: 'Simple tone',
        complex: 'Complex contour tone'
      },
      tone_domain: {
        word_culminative: 'Word-culminative',
        word_melody: 'Word melody',
        syllable_privative: 'Syllable-privative',
        omnisyllabic_contour: 'Omnisyllabic contour'
      },
      affix_tone_policy: {
        toneless: 'Toneless affixes',
        stem_spread: 'Stem-spread tone',
        default_low: 'Default low affix',
        polar: 'Polar affix tone'
      },
      sandhi_regime: {
        none: 'No sandhi',
        meeussen: "Meeussen's OCP",
        contour_dissimilation: 'Contour dissimilation',
        contour_sandhi: 'Contour sandhi',
        right_dominant: 'Right-dominant sandhi',
        left_dominant: 'Left-dominant sandhi'
      }
    };
    const sub = maps[k] || {};
    return sub[v] || titleFromCode(val);
  }

  function humanCellHeader(cellId) {
    const map = {
      citation: 'CITATION',
      nom_sg: 'NOM.SG',
      acc_sg: 'ACC.SG',
      gen_sg: 'GEN.SG',
      loc_sg: 'LOC.SG',
      dat_sg: 'DAT.SG',
      ins_sg: 'INS.SG',
      abl_sg: 'ABL.SG',
      voc_sg: 'VOC.SG',
      obl_sg: 'OBL.SG',
      erg_sg: 'ERG.SG',
      abs_sg: 'ABS.SG',
      nom_pl: 'NOM.PL',
      acc_pl: 'ACC.PL',
      obl_pl: 'OBL.PL',
      gen_pl: 'GEN.PL',
      loc_pl: 'LOC.PL',
      dat_pl: 'DAT.PL',
      ins_pl: 'INS.PL',
      abl_pl: 'ABL.PL',
      erg_pl: 'ERG.PL',
      abs_pl: 'ABS.PL',
      nom_du: 'NOM.DU',
      obl_du: 'OBL.DU',
      prs_3sg: 'PRS.3SG',
      prs_1sg: 'PRS.1SG',
      prs_2sg: 'PRS.2SG',
      prs_pl: 'PRS.PL',
      prs_1pl: 'PRS.1PL',
      prs_2pl: 'PRS.2PL',
      prs_3pl: 'PRS.3PL',
      pst_3sg: 'PST.3SG',
      pst_1sg: 'PST.1SG',
      pst_2sg: 'PST.2SG',
      pst_pl: 'PST.PL',
      pst_1pl: 'PST.1PL',
      pst_2pl: 'PST.2PL',
      pst_3pl: 'PST.3PL',
      fut_3sg: 'FUT.3SG',
      fut_1sg: 'FUT.1SG',
      fut_2sg: 'FUT.2SG',
      fut_pl: 'FUT.PL',
      pfv: 'PFV',
      imp_2sg: 'IMP.2SG',
      ptcp: 'PTCP',
      inf: 'INF',
      pred: 'PRED',
      attr: 'ATTR'
    };
    const key = String(cellId || '').toLowerCase();
    return map[key] || String(cellId || '').replace(/_/g, '.').toUpperCase();
  }

  function humanCellTooltip(cellId) {
    const tips = {
      citation: 'Citation / bare stem form',
      nom_sg: 'Nominative singular',
      acc_sg: 'Accusative singular',
      gen_sg: 'Genitive singular',
      loc_sg: 'Locative singular',
      dat_sg: 'Dative singular',
      ins_sg: 'Instrumental singular',
      abl_sg: 'Ablative singular',
      voc_sg: 'Vocative singular',
      obl_sg: 'Oblique singular',
      erg_sg: 'Ergative singular',
      abs_sg: 'Absolutive singular',
      nom_pl: 'Nominative plural',
      acc_pl: 'Accusative plural',
      obl_pl: 'Oblique plural',
      gen_pl: 'Genitive plural',
      loc_pl: 'Locative plural',
      dat_pl: 'Dative plural',
      ins_pl: 'Instrumental plural',
      abl_pl: 'Ablative plural',
      erg_pl: 'Ergative plural',
      abs_pl: 'Absolutive plural',
      nom_du: 'Nominative dual',
      obl_du: 'Oblique dual',
      prs_3sg: 'Present 3rd singular (3SG.PRS)',
      prs_1sg: 'Present 1st singular',
      prs_2sg: 'Present 2nd singular',
      prs_pl: 'Present plural',
      prs_1pl: 'Present 1st plural',
      prs_2pl: 'Present 2nd plural',
      prs_3pl: 'Present 3rd plural',
      pst_3sg: 'Past 3rd singular',
      pst_1sg: 'Past 1st singular',
      pst_2sg: 'Past 2nd singular',
      pst_pl: 'Past plural',
      pst_1pl: 'Past 1st plural',
      pst_2pl: 'Past 2nd plural',
      pst_3pl: 'Past 3rd plural',
      fut_3sg: 'Future 3rd singular',
      fut_1sg: 'Future 1st singular',
      fut_2sg: 'Future 2nd singular',
      fut_pl: 'Future plural',
      pfv: 'Perfective aspect',
      imp_2sg: 'Imperative 2nd singular',
      ptcp: 'Participle (non-finite)',
      inf: 'Infinitive',
      pred: 'Predicative adjective',
      attr: 'Attributive adjective'
    };
    const key = String(cellId || '').toLowerCase();
    return tips[key] || humanCellHeader(cellId);
  }

  function humanTag(tag) {
    const map = {
      SUB: 'Sound Change',
      SOUND_CHANGE: 'Sound Change',
      INS: 'Epenthesis',
      DEL: 'Deletion',
      COAL: 'Coalescence',
      SPLIT: 'Phonological Split',
      META: 'Metathesis',
      TRANSPHON: 'Tonogenesis',
      TONOGENESIS: 'Tonogenesis',
      TONE_DRIFT: 'Tonal Drift',
      TONE_LOSS: 'Tone Loss',
      PROSODY_SHIFT: 'Prosody / Syllable Shift',
      COMP_LEN: 'Compensatory Lengthening',
      REDOCK: 'Tone Re-docking',
      FUSION: 'Boundary Fusion',
      AFFIX: 'Affixation',
      COMPOUND: 'Compounding',
      REDUP: 'Reduplication',
      ANALOGY: 'Analogical Leveling',
      CITATION_SHIFT: 'Citation Shift',
      CELL_GAIN: '+CELL',
      CELL_LOSS: '−CELL',
      CLASS_SPLIT: 'Class Split',
      SEM_SHIFT: 'Semantic Shift',
      LOAN: 'Borrowing',
      NOISE: 'Transcription Noise',
      ALLOMORPHY: 'Stem Allomorphy'
    };
    const key = String(tag || '').toUpperCase();
    return map[key] || titleFromCode(tag);
  }

  function humanEventKind(kind) {
    const map = {
      borrowing: 'Lexical Borrowing',
      tonogenesis: 'Tonogenesis',
      tone_drift: 'Tonal Drift',
      tone_loss: 'Tone Loss',
      prosody_shift: 'Prosody / Syllable Shift',
      morphology: 'Morphological Innovation',
      semantic_shift: 'Semantic Shift',
      noise: 'Transcription Noise',
      sound_change: 'Sound Change'
    };
    const key = String(kind || '').toLowerCase();
    return map[key] || titleFromCode(kind);
  }

  function humanRuleFamily(rf) {
    const map = {
      lenition: 'Lenition',
      fortition: 'Fortition',
      palatalization: 'Palatalization',
      assimilation: 'Assimilation',
      vowel_shift: 'Vowel Shift',
      deletion_epenthesis: 'Deletion / Epenthesis',
      merger_split: 'Merger / Split',
      prosody_tonogenesis: 'Prosody & Tonogenesis'
    };
    const key = String(rf || '').toLowerCase();
    return map[key] || titleFromCode(rf);
  }

  function humanOracleRegime(r) {
    const map = {
      blind_observed__with_outgroups: 'Daughter forms + outgroups (blind)',
      blind_observed__subtree_only: 'Subtree daughter forms only (blind)',
      oracle_cognacy: 'Oracle cognate sets (upper bound)'
    };
    return map[r] || titleFromCode(r);
  }

  function humanOracleView(v) {
    const map = {
      raw_tokens: 'Full segments + tones + boundaries',
      segmental_only: 'Segments only (tones stripped)',
      boundary_stripped_relabel: 'Boundary-stripped (up to relabeling)'
    };
    return map[v] || titleFromCode(v);
  }

  function humanOracleSubset(s) {
    const map = {
      all_concepts: 'All concepts',
      fully_cognate_at_node: 'Fully cognate across clade',
      inherited_non_loan: 'Inherited (excluding loans)',
      non_loan_concepts: 'Non-loan concepts',
      paradigm_concepts: 'Inflected paradigm concepts'
    };
    return map[s] || titleFromCode(s);
  }

  function humanFailureMode(mode) {
    const map = {
      identifiable: 'Uniquely identifiable',
      identifiable_up_to_relabel: 'Identifiable up to relabeling',
      pan_clade_merger: 'Pan-clade phonological merger',
      pan_clade_deletion: 'Pan-clade segment deletion',
      secondary_split_trigger_lost: 'Split conditioning context lost',
      complementary_grouping_ambiguity: 'Complementary distribution ambiguity',
      lexical_etymon_tie: 'Competing cognate sets (lexical tie)',
      parallel_semantic_shift_homoplasy: 'Parallel semantic shift (homoplasy)',
      cryptic_loan_masking: 'Masked by cryptic borrowing',
      noise_corruption: 'Transcription / noise corruption',
      unattested_cognate: 'Unattested cognate in clade'
    };
    const key = String(mode || '').toLowerCase();
    return map[key] || titleFromCode(mode);
  }

  function humanValidityLabel(v) {
    const map = {
      validated_target: 'Uniquely Reconstructible',
      provisional_proxy: 'Up to Relabeling',
      underdetermined: 'Ambiguous (Tied)'
    };
    return map[v] || titleFromCode(v || 'unknown');
  }

  function isolationLevel(val) {
    const n = Number(val || 0);
    if (n < 0.35) return 'low';
    if (n < 0.65) return 'moderate';
    return 'high';
  }

  function stopPlayback() {
    state.playing = false;
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
  }

  function resetGeoCamera() {
    state.geoZoom = 1.0;
    state.geoPanX = 0.0;
    state.geoPanY = 0.0;
  }

  function initFamilyDefaults(fam) {
    stopPlayback();
    resetGeoCamera();
    if (!fam) return;
    const nodes = fam.tree.nodes || [];
    const branches = fam.tree.branches || [];
    state.selectedNodeId = fam.tree.root_id || (nodes[0] && nodes[0].id) || null;
    state.selectedBranchId = branches.length ? branches[0].id : null;
    state.timeKy = Number(fam.tree.root_depth_ky || 0);

    const concepts = fam.concepts || [];
    const preferred =
      concepts.find(c => c.id === 'CONCEPT_009') ||
      concepts.find(c => c.has_loan || c.has_compound) ||
      concepts[0];
    state.selectedConceptId = preferred ? preferred.id : null;
    const leaves = nodes.filter(n => n.is_leaf);
    state.traceTargetNodeId = leaves.length ? leaves[leaves.length - 1].id : state.selectedNodeId;

    const pConcepts = (fam.paradigms && fam.paradigms.concepts) || [];
    state.paradigmConceptId = pConcepts.includes('CONCEPT_010')
      ? 'CONCEPT_010'
      : (pConcepts[0] || null);

    const regimes = (fam.oracle && fam.oracle.regimes) || [];
    const views = (fam.oracle && fam.oracle.views) || [];
    const summaries = (fam.oracle && fam.oracle.summaries) || [];
    const subsets = [];
    summaries.forEach(s => {
      if (s && s.subset && !subsets.includes(s.subset)) subsets.push(s.subset);
    });
    if (regimes.length && !regimes.includes(state.oracleRegime)) {
      state.oracleRegime = regimes[0];
    }
    if (views.length && !views.includes(state.oracleView)) {
      state.oracleView = views[0];
    }
    if (subsets.length && !subsets.includes(state.oracleSubset)) {
      state.oracleSubset = subsets[0];
    }

    const recKeys = Object.keys((fam.oracle && fam.oracle.records) || {});
    state.oracleSelectedKey = recKeys.length ? recKeys[0] : null;
    const rvKey = state.oracleRegime + '|' + state.oracleView;
    const underKey = recKeys.find(k => {
      const r = fam.oracle.records[k];
      return r && r.rv && r.rv[rvKey] && r.rv[rvKey].v === 'underdetermined';
    });
    if (underKey) state.oracleSelectedKey = underKey;

    // Tab 5 defaults
    const recons = Array.isArray(fam.reconstructions) ? fam.reconstructions : [];
    state.reconRunIdx = 0;
    state.reconSubView = 'all';
    state.reconConceptSearch = '';
    state.reconConceptFilter = 'all';
    state.reconSelectedConceptId = concepts.length ? concepts[0].id : null;
    state.reconSelectedGtBranch = null;
    state.reconSelectedModelBranch = null;
    if (recons.length) {
      initReconDefaultsForRun(fam, recons[0]);
    } else if (state.tab === 'recon') {
      state.tab = 'phylo';
    }
  }

  async function decodeInitialPayload() {
    const plainEl = document.getElementById('synthphylo-payload');
    if (plainEl) {
      return JSON.parse(plainEl.textContent || '{}');
    }
    const gzEl = document.getElementById('synthphylo-payload-gz');
    if (gzEl) {
      const b64 = (gzEl.textContent || '').trim();
      const binStr = atob(b64);
      const bytes = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
      const ds = new DecompressionStream('gzip');
      const stream = new Blob([bytes]).stream().pipeThrough(ds);
      const text = await new Response(stream).text();
      return JSON.parse(text);
    }
    return { families: [] };
  }

  function isChaoTone(tok) {
    return /^[¹²³⁴⁵]{1,3}$/.test(tok || '');
  }

  function humanStressSystem(sys) {
    const map = {
      lexical: 'Lexical',
      penultimate: 'Penultimate',
      weight_sensitive: 'Weight-sensitive',
      initial: 'Initial',
      final: 'Final',
      none: 'None'
    };
    const key = String(sys || '').trim().toLowerCase();
    return map[key] || titleFromCode(sys);
  }

  function stressSystemColorVar(sys) {
    const key = String(sys || '').trim().toLowerCase();
    switch (key) {
      case 'lexical': return 'var(--chart-5)';
      case 'weight_sensitive': return 'var(--chart-4)';
      case 'penultimate': return 'var(--chart-1)';
      case 'initial': return 'var(--chart-2)';
      case 'final': return 'var(--chart-3)';
      case 'none': return 'var(--muted-foreground)';
      default: return 'var(--muted-foreground)';
    }
  }

  function renderStressSystemBadge(sys) {
    if (!sys) return '';
    return pillHtml(
      'Stress: ' + humanStressSystem(sys),
      stressSystemColorVar(sys),
      'Stress system: ' + String(sys)
    );
  }

  function renderSyllableGrammarBadge(sg) {
    if (!sg || typeof sg !== 'object') return '';
    const hasMo = sg.max_onset !== undefined && sg.max_onset !== null;
    const hasMc = sg.max_coda !== undefined && sg.max_coda !== null;
    const sgLbl = sg.label || ('O≤' + sg.max_onset + '/C≤' + sg.max_coda);
    const tuplePart = (hasMo && hasMc) ? (' (' + sg.max_onset + ',' + sg.max_coda + ')') : '';
    return pillHtml(
      'Syllables: ' + sgLbl + tuplePart,
      'var(--chart-2)',
      'Syllable grammar: max_onset=' + sg.max_onset + ', max_coda=' + sg.max_coda
    );
  }

  function renderLeafStressTranscribedBadge(val) {
    if (val === true) {
      return pillHtml('ˈ transcribed', 'var(--chart-5)', 'Primary stress (ˈ) transcribed in leaf doculect forms');
    }
    if (val === false) {
      return pillHtml('unmarked', 'var(--muted-foreground)', 'Primary stress not transcribed in leaf doculect forms');
    }
    return '';
  }

  function renderProsodyReasonPill(reason) {
    const r = String(reason || '').trim().toLowerCase();
    if (!r) return '';
    if (r === 'standalone_stress_shift') {
      return pillHtml('Standalone stress shift', 'var(--chart-5)', 'Independent diachronic stress-system reanalysis');
    }
    if (r === 'syllable_grammar_drift') {
      return pillHtml('Syllable-template drift', 'var(--chart-2)', 'Diachronic change in syllable onset/coda bounds');
    }
    return pillHtml(r.replace(/_/g, ' '), 'var(--chart-6)', 'Prosody shift mechanism: ' + reason);
  }

  function humanTailTag(tag) {
    return String(tag || '')
      .trim()
      .replace(/_/g, ' ')
      .replace(/\b5v\b/gi, '5V');
  }

  function renderTailTagBadge(tag) {
    if (!tag) return '';
    return pillHtml(
      'WALS: ' + humanTailTag(tag),
      'var(--warning)',
      'WALS rare typological tail: ' + String(tag)
    );
  }

  function renderToneRegimePills(node) {
    if (!node || typeof node !== 'object') return '';
    const reg = node.tone_regime || (node.tone_meta && node.tone_meta.tone_regime) || '';
    const dom = node.tone_domain || (node.tone_meta && node.tone_meta.tone_domain) || '';
    const pills = [];
    if (reg && String(reg).toLowerCase() !== 'atonal') {
      pills.push(pillHtml(humanToneMetaLabel('tone_regime', reg), 'var(--chart-4)', 'tone_regime=' + reg));
    }
    if (dom && String(dom).toLowerCase() !== 'none') {
      pills.push(pillHtml(humanToneMetaLabel('tone_domain', dom), 'var(--chart-4)', 'tone_domain=' + dom));
    }
    return pills.join(' ');
  }

  function renderAttestedToneChips(node, maxShow) {
    if (!node || typeof node !== 'object') return '';
    const attested = Array.isArray(node.attested_tone_categories) ? node.attested_tone_categories : [];
    let items = [];
    if (attested.length) {
      items = attested.map(it => ({
        cat: String((it && it.category) || ''),
        chao: String((it && it.chao) || ''),
        checked: Boolean(it && it.checked)
      })).filter(it => it.cat);
    } else if (node.tones && typeof node.tones === 'object') {
      items = Object.entries(node.tones).map(([k, v]) => ({
        cat: String(k),
        chao: String(v || ''),
        checked: false
      }));
    }
    if (!items.length) return '';
    const limit = (maxShow && maxShow > 0) ? maxShow : items.length;
    const shown = items.slice(0, limit);
    const chips = shown.map(it => {
      const lbl = it.chao ? (it.cat + ' ' + it.chao) : it.cat;
      const tip = 'Attested tone category ' + it.cat + (it.chao ? (' → ' + it.chao) : '') + (it.checked ? ' (checked syllable)' : '');
      return '<span title="' + esc(tip) + '" class="inline-block px-1.5 py-0.5 rounded text-[11px] font-mono border border-[var(--chart-4)] text-[var(--chart-4)] bg-[var(--content)]">' + escHtmlWithTones(lbl) + (it.checked ? '<sup class="ml-0.5 opacity-80">D</sup>' : '') + '</span>';
    });
    if (items.length > limit) {
      chips.push('<span class="text-[11px] font-mono text-[var(--muted-foreground)]">+' + esc(items.length - limit) + '</span>');
    }
    return chips.join(' ');
  }

  function renderPrimaryStressText(text) {
    const str = String(text || '');
    if (!str.includes('ˈ') && !str.includes('ˌ')) return escHtmlWithTones(str);
    return str.split(/([ˈˌ])/).map(part => {
      if (part === 'ˈ') return '<span class="text-[var(--chart-5)] font-bold" title="Primary stress">ˈ</span>';
      if (part === 'ˌ') return '<span class="text-[var(--chart-3)] font-bold" title="Secondary stress">ˌ</span>';
      return escHtmlWithTones(part);
    }).join('');
  }

  function renderFormSurfaceHtml(f, isLeaf) {
    if (!f) return '';
    const rawForm = String(f.form || '');
    const displayForm = (rawForm.includes('ˈ') || rawForm.includes('ˌ'))
      ? rawForm
      : (f.stress_marked_form ? String(f.stress_marked_form) : rawForm);
    return (isLeaf ? '' : '*') + renderPrimaryStressText(displayForm);
  }

  function roleColorVar(role) {
    switch (role) {
      case 'root': return 'var(--chart-1)';
      case 'prefix': return 'var(--chart-2)';
      case 'suffix': return 'var(--chart-3)';
      case 'compound_stem': return 'var(--chart-4)';
      case 'reduplicant': return 'var(--chart-5)';
      case 'infix': return 'var(--chart-6)';
      default: return 'var(--chart-1)';
    }
  }

  function roleHumanName(role) {
    switch (role) {
      case 'root': return 'Root morpheme';
      case 'prefix': return 'Prefix';
      case 'suffix': return 'Suffix';
      case 'compound_stem': return 'Compound stem';
      case 'reduplicant': return 'Reduplicant';
      case 'infix': return 'Infix';
      default: return 'Morpheme';
    }
  }

  function badgeColorClass(badge) {
    switch (badge) {
      case 'LOAN': return 'border-[var(--chart-4)] text-[var(--chart-4)]';
      case 'SEM_SHIFT': return 'border-[var(--warning)] text-[var(--warning)]';
      case 'COMPOUND':
      case 'FUSION': return 'border-[var(--chart-2)] text-[var(--chart-2)]';
      case 'ANALOGY':
      case 'CITATION_SHIFT':
      case 'AFFIX': return 'border-[var(--chart-3)] text-[var(--chart-3)]';
      case 'CELL_GAIN': return 'border-[var(--success)] text-[var(--success)]';
      case 'CELL_LOSS': return 'border-[var(--warning)] text-[var(--warning)]';
      case 'CLASS_SPLIT': return 'border-[var(--chart-5)] text-[var(--chart-5)]';
      case 'TONOGENESIS':
      case 'TRANSPHON':
      case 'TONE_DRIFT':
      case 'TONE_LOSS':
      case 'REDOCK': return 'border-[var(--chart-4)] text-[var(--chart-4)]';
      case 'PROSODY_SHIFT': return 'border-[var(--chart-6)] text-[var(--chart-6)]';
      case 'NOISE': return 'border-[var(--error)] text-[var(--error)]';
      case 'ALLOMORPHY': return 'border-[var(--chart-5)] text-[var(--chart-5)]';
      default: return 'border-[var(--border)] text-[var(--muted-foreground)]';
    }
  }

  // Unified color-coded morpheme chips with integrated Chao tone superscripts & primary (ˈ) / secondary (ˌ) stress
  function renderMorphTokens(tokens, slices, nowrap, stressedTokenIdx, secondaryTokenIndices) {
    const toks = tokens || [];
    if (!toks.length) return '';

    const hasExplicitStressIdx =
      stressedTokenIdx !== null &&
      stressedTokenIdx !== undefined &&
      !Number.isNaN(Number(stressedTokenIdx));
    const stressIdxNum = hasExplicitStressIdx ? Number(stressedTokenIdx) : -1;
    const secStressSet = new Set(
      Array.isArray(secondaryTokenIndices)
        ? secondaryTokenIndices.map(Number).filter(n => !Number.isNaN(n) && n !== stressIdxNum)
        : []
    );

    const orderedSlices = (slices || []).slice().sort((a, b) => a.start - b.start);
    const items = [];

    if (!orderedSlices.length) {
      // Fallback: group contiguous non-boundary tokens into chips
      let buf = [];
      toks.forEach((tok, idx) => {
        if (tok === '+' || tok === '-') {
          if (buf.length) {
            items.push({ kind: 'slice', role: 'root', toks: buf, sl: null });
            buf = [];
          }
          items.push({ kind: 'boundary', sym: tok });
        } else {
          buf.push({ tok: tok, idx: idx });
        }
      });
      if (buf.length) items.push({ kind: 'slice', role: 'root', toks: buf, sl: null });
    } else {
      let cursor = 1; // 1-based token index
      orderedSlices.forEach(sl => {
        while (cursor < sl.start && cursor <= toks.length) {
          const tok = toks[cursor - 1];
          if (tok === '+' || tok === '-') {
            items.push({ kind: 'boundary', sym: tok });
          } else {
            items.push({ kind: 'slice', role: 'root', toks: [{ tok: tok, idx: cursor - 1 }], sl: null });
          }
          cursor++;
        }
        const s0 = Math.max(0, sl.start - 1);
        const e0 = Math.min(toks.length, sl.end);
        const sliceToks = [];
        for (let ti = s0; ti < e0; ti++) {
          sliceToks.push({ tok: toks[ti], idx: ti });
        }
        if (sliceToks.length) {
          items.push({ kind: 'slice', role: sl.role || 'root', toks: sliceToks, sl: sl });
        }
        cursor = Math.max(cursor, sl.end + 1);
      });
      while (cursor <= toks.length) {
        const tok = toks[cursor - 1];
        if (tok === '+' || tok === '-') {
          items.push({ kind: 'boundary', sym: tok });
        } else {
          items.push({ kind: 'slice', role: 'root', toks: [{ tok: tok, idx: cursor - 1 }], sl: null });
        }
        cursor++;
      }
    }

    const htmlParts = items.map(it => {
      if (it.kind === 'boundary') {
        const displaySym = it.sym === '-' ? '–' : '+';
        const tip = it.sym === '-' ? 'Affix boundary' : 'Compound boundary';
        return '<span title="' + esc(tip) + '" class="mx-0.5 font-mono font-bold text-xs text-[var(--muted-foreground)] select-none">' + esc(displaySym) + '</span>';
      }
      const role = it.role || 'root';
      const col = roleColorVar(role);
      const sl = it.sl;
      const cogHint = sl ? (state.showGroundTruth ? (sl.etymon || '') : (sl.blind_cog || '')) : '';
      const tipParts = [roleHumanName(role)];
      if (cogHint) tipParts.push(cogHint);
      if (sl && sl.doubt) tipParts.push('uncertain cognacy');

      const innerHtml = it.toks.map(entry => {
        const tok = entry.tok;
        const ti = entry.idx;
        if (isChaoTone(tok)) {
          return formatChaoSup(esc(tok));
        }
        const tokStr = String(tok || '');
        if (tokStr.startsWith('ˈ')) {
          return '<span class="text-[var(--chart-5)] font-bold" title="Primary stress">ˈ</span>' + escHtmlWithTones(tokStr.slice(1));
        }
        if (tokStr.startsWith('ˌ')) {
          return '<span class="text-[var(--chart-3)] font-bold" title="Secondary stress">ˌ</span>' + escHtmlWithTones(tokStr.slice(1));
        }
        if (hasExplicitStressIdx && ti === stressIdxNum) {
          return '<span class="text-[var(--chart-5)] font-bold" title="Primary stress">ˈ</span>' + escHtmlWithTones(tokStr);
        }
        if (secStressSet.has(ti)) {
          return '<span class="text-[var(--chart-3)] font-bold" title="Secondary stress">ˌ</span>' + escHtmlWithTones(tokStr);
        }
        return escHtmlWithTones(tokStr);
      }).join('');

      return (
        '<span title="' + esc(tipParts.join(' · ')) + '" ' +
        'class="inline-block px-2 py-0.5 rounded-md text-xs font-mono font-semibold border whitespace-nowrap" ' +
        'style="color:' + col + ';border-color:color-mix(in srgb, ' + col + ' 45%, transparent);background:color-mix(in srgb, ' + col + ' 10%, transparent);">' +
        innerHtml +
        '</span>'
      );
    });

    return '<span class="inline-flex ' + (nowrap ? 'flex-nowrap whitespace-nowrap' : 'flex-wrap') + ' items-center gap-y-1">' + htmlParts.join('') + '</span>';
  }

  function renderBadges(badges) {
    if (!badges || !badges.length) return '';
    return badges.map(b =>
      '<span title="' + esc(b) + '" class="inline-block px-1.5 py-0.5 rounded text-xs font-medium border ' + badgeColorClass(b) + '">' + esc(humanTag(b)) + '</span>'
    ).join(' ');
  }

  function pillHtml(text, colorVar, titleText) {
    const col = colorVar || 'var(--border)';
    const txtCol = colorVar || 'var(--muted-foreground)';
    const titleAttr = titleText ? (' title="' + esc(titleText) + '"') : '';
    return '<span' + titleAttr + ' class="inline-block px-1.5 py-0.5 rounded text-[11px] font-mono border bg-[var(--content)]" style="border-color:' + col + ';color:' + txtCol + ';">' + escHtmlWithTones(text) + '</span>';
  }

  function parseMarginalList(rawVal) {
    if (!rawVal) return [];
    const arr = Array.isArray(rawVal)
      ? rawVal.map(s => String(s || '').trim())
      : String(rawVal).split(/[,;\s]+/).map(s => s.trim());
    const out = [];
    arr.forEach(s => {
      const clean = s.replace(/^\/+|\/+$/g, '');
      if (clean && clean.toLowerCase() !== 'none' && !out.includes(clean)) out.push(clean);
    });
    return out;
  }

  function formatSignedPrestige(val) {
    const n = Number(val);
    if (Number.isNaN(n)) return '0.0';
    if (Math.abs(n) < 1e-9) return '0.0';
    return (n > 0 ? '+' : '') + Number(n.toFixed(2));
  }

  function collectV03ProvenancePills(obj) {
    if (!obj || typeof obj !== 'object') return [];
    const pills = [];
    if (obj.areal_source_branch_id) {
      pills.push(pillHtml('Sprachbund ← ' + obj.areal_source_branch_id, 'var(--chart-4)', 'Areal sound-change diffusion (Sprachbund)'));
    }
    if (obj.linkage_origin_branch_id || obj.linkage_group_id) {
      pills.push(pillHtml('Linkage ↔ ' + (obj.linkage_origin_branch_id || obj.linkage_group_id), 'var(--chart-6)', 'Post-split dialect-continuum linkage'));
    }
    const hopN = Number(obj.wanderwort_hop || 0);
    if (obj.wanderwort_chain_id || hopN > 0) {
      pills.push(pillHtml(hopN > 0 ? ('Wanderwort hop #' + hopN) : 'Wanderwort', 'var(--chart-4)', obj.wanderwort_chain_id || 'Multi-hop Wanderwort cascade'));
    }
    const repN = Number(obj.phonotactic_repairs || 0);
    if (repN > 0) {
      const strat = (obj.repair_strategy && obj.repair_strategy !== 'none') ? (' ' + obj.repair_strategy) : '';
      pills.push(pillHtml('repaired: ' + repN + strat, 'var(--chart-2)', 'Phonotactic syllable repair on borrowed stem'));
    }
    const mSegs = parseMarginalList(obj.imported_marginal_segments);
    if (mSegs.length) {
      pills.push(pillHtml('Marginal: ' + mSegs.map(s => '/' + s + '/').join(', '), 'var(--chart-4)', 'Imported marginal loan phoneme(s)'));
    }
    if (obj.grammaticalized_from) {
      pills.push(pillHtml('grammaticalized < ' + obj.grammaticalized_from, 'var(--chart-3)', 'Grammaticalized from lexical root'));
    }
    return pills;
  }

  function parseCellListJs(rawVal) {
    if (!rawVal) return [];
    const arr = Array.isArray(rawVal)
      ? rawVal.map(s => String(s || '').trim())
      : String(rawVal).split(',').map(s => s.trim());
    return arr.filter(s => s && s.toLowerCase() !== 'none' && s.toLowerCase() !== 'null');
  }

  function extractCellPressureMultJs(obj) {
    if (!obj || typeof obj !== 'object') return null;
    const keys = ['cell_pressure_multiplier', 'cell_count_analogy_multiplier', 'analogy_multiplier', 'cell_count_multiplier'];
    for (let i = 0; i < keys.length; i++) {
      const v = obj[keys[i]];
      if (v !== null && v !== undefined && v !== '' && !Number.isNaN(Number(v))) {
        return Number(v);
      }
    }
    return null;
  }

  function collectV04MorphPills(obj, tagHint) {
    if (!obj || typeof obj !== 'object') return [];
    const pills = [];
    const op = String(obj.operation || obj.kind || '').toLowerCase();
    const t = String(tagHint || obj.tag || '').toUpperCase();

    if (op === 'paradigm_feature_gain' || t === 'CELL_GAIN') {
      const added = parseCellListJs(obj.added_cells);
      const delta = (obj.cells_before !== undefined && obj.cells_after !== undefined)
        ? Math.max(0, Number(obj.cells_after) - Number(obj.cells_before))
        : added.length;
      const gainLbl = delta > 0 ? ('+' + delta + (delta === 1 ? ' cell' : ' cells')) : '+cells';
      pills.push(pillHtml(gainLbl, 'var(--success)', 'Paradigm feature gain (morphosyntactic expansion)'));
      if (obj.grammaticalized && !obj.grammaticalized_from && !obj.grammaticalized_source_form) {
        pills.push(pillHtml('grammaticalized', 'var(--chart-3)', 'New inflectional exponent grammaticalized from lexical donor'));
      }
      if (obj.e_score !== undefined && obj.e_score !== null && obj.i_score !== undefined && obj.i_score !== null) {
        pills.push(pillHtml('E=' + fmtNum(obj.e_score, 2) + ' · I=' + fmtNum(obj.i_score, 2), 'var(--chart-6)', 'Post-event Ackerman–Malouf E/I complexity'));
      }
    } else if (op === 'paradigm_feature_loss' || t === 'CELL_LOSS') {
      const removed = parseCellListJs(obj.removed_cells);
      const delta = (obj.cells_before !== undefined && obj.cells_after !== undefined)
        ? Math.max(0, Number(obj.cells_before) - Number(obj.cells_after))
        : removed.length;
      const lossBase = delta > 0 ? ('−' + delta + (delta === 1 ? ' cell' : ' cells')) : '−cells';
      const lossLbl = obj.homophonous_triggered ? (lossBase + ' / syncretism') : lossBase;
      pills.push(pillHtml(lossLbl, 'var(--warning)', obj.homophonous_triggered ? 'Phonologically triggered syncretism / feature loss' : 'Paradigm feature loss / syncretism'));
      if (Number(obj.citation_shifts_count || 0) > 0) {
        pills.push(pillHtml('citation shift (' + obj.citation_shifts_count + ')', 'var(--chart-3)', 'Dropped citation cell triggered citation-cell shift'));
      }
      if (obj.e_score !== undefined && obj.e_score !== null && obj.i_score !== undefined && obj.i_score !== null) {
        pills.push(pillHtml('E=' + fmtNum(obj.e_score, 2) + ' · I=' + fmtNum(obj.i_score, 2), 'var(--chart-6)', 'Post-event Ackerman–Malouf E/I complexity'));
      }
    } else if (op === 'paradigm_class_split' || t === 'CLASS_SPLIT') {
      const clsLbl = obj.new_class_id ? ('+' + obj.new_class_id) : 'class split';
      pills.push(pillHtml(clsLbl, 'var(--chart-5)', 'Compact low-E inflectional class split'));
      if (obj.condition) {
        pills.push(pillHtml(String(obj.condition).replace(/_/g, ' '), 'var(--chart-2)', 'Class split conditioning'));
      }
      if (obj.e_score !== undefined && obj.e_score !== null && obj.i_score !== undefined && obj.i_score !== null) {
        pills.push(pillHtml('E=' + fmtNum(obj.e_score, 2) + ' · I=' + fmtNum(obj.i_score, 2), 'var(--chart-6)', 'Post-event Ackerman–Malouf E/I complexity'));
      }
    }

    if (op === 'analogical_leveling' || t === 'ANALOGY') {
      const mult = extractCellPressureMultJs(obj);
      if (mult !== null) {
        pills.push(pillHtml('cell pressure ×' + fmtNum(mult, 2), 'var(--chart-3)', 'Cell-count analogical leveling pressure multiplier'));
      }
    }
    return pills;
  }

  function getAncestorPath(fam, targetNodeId) {
    const byId = {};
    (fam.tree.nodes || []).forEach(n => { byId[n.id] = n; });
    const path = [];
    let cur = byId[targetNodeId];
    let guard = 0;
    while (cur && guard < 100) {
      path.push(cur);
      cur = cur.parent_id ? byId[cur.parent_id] : null;
      guard++;
    }
    return path.reverse();
  }

  function currentStandaloneTheme() {
    const attr = document.documentElement && document.documentElement.getAttribute
      ? document.documentElement.getAttribute('data-sp-theme')
      : null;
    if (attr === 'dark' || attr === 'light') return attr;
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) return 'dark';
    return 'light';
  }

  function isNarrowViewport() {
    return (window.innerWidth || 1280) < 1024;
  }

  function smoothScrollToId(id) {
    const target = document.getElementById(id);
    if (target && typeof target.scrollIntoView === 'function') {
      try {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      } catch (_) {}
    }
  }

  // -------------------------------------------------------------------------
  // Header + Family Switcher + KPI Bar + Tabs
  // -------------------------------------------------------------------------
  function shortPreset(preset) {
    const map = {
      open: 'Open Dynamic',
      standard: 'Agglutinative',
      tonal_sinosphere: 'Tonal Sinosphere',
      fusional_paradigmatic: 'Fusional',
      high_contact_sprachbund: 'Sprachbund',
      sprachbund: 'Sprachbund',
      icelandic_isolate: 'Island Isolate',
      isolate: 'Island Isolate',
      golden_fixture: 'Golden Reference'
    };
    const key = String(preset || '').toLowerCase();
    return map[key] || humanPreset(preset);
  }

  function renderHeader() {
    const fam = curFam();
    const el = document.getElementById('sp-header');
    if (!fam || !el) return;
    const s = fam.summary || {};

    const switcherButtons = state.families.map((f, idx) => {
      const active = idx === state.familyIdx;
      const nRuns = Array.isArray(f.reconstructions) ? f.reconstructions.length : 0;
      const runBadge = nRuns > 0
        ? '<span class="ml-1 px-1 py-0.25 rounded text-[10px] font-mono ' + (active ? 'bg-black/20' : 'bg-[var(--secondary)] text-[var(--primary)]') + '">' + esc(nRuns) + (nRuns === 1 ? ' run' : ' runs') + '</span>'
        : '';
      return (
        '<button type="button" data-fam-idx="' + idx + '" aria-pressed="' + (active ? 'true' : 'false') + '" ' +
        'title="' + esc(f.family_id + ' — ' + humanPreset(f.preset)) + '" ' +
        'class="sp-fam-btn text-xs">' +
        '<span class="font-mono text-[11px] font-bold leading-tight">' + esc(f.family_id) + runBadge + '</span>' +
        '<span class="text-[11px] leading-tight ' + (active ? 'opacity-90' : 'text-[var(--muted-foreground)]') + '">' + esc(shortPreset(f.preset)) + '</span>' +
        '</button>'
      );
    }).join('');

    const familySelectOptions = state.families.map((f, idx) => (
      '<option value="' + idx + '"' + (idx === state.familyIdx ? ' selected' : '') + '>' +
      esc(f.family_id + ' · ' + humanPreset(f.preset)) +
      '</option>'
    )).join('');

    const tonalVal = s.is_tonal
      ? ('Tonal (' + String(s.tonal_node_count || 0) + ' nodes)')
      : 'Non-tonal';
    const hasParCellSpan = s.paradigm_cell_min !== null && s.paradigm_cell_min !== undefined && s.paradigm_cell_max !== null && s.paradigm_cell_max !== undefined;
    const parCellSpanStr = hasParCellSpan
      ? (Number(s.paradigm_cell_min) === Number(s.paradigm_cell_max)
          ? String(s.paradigm_cell_min)
          : (String(s.paradigm_cell_min) + '–' + String(s.paradigm_cell_max)))
      : '';
    const morphKpiVal = hasParCellSpan
      ? (humanMorphology(s.morphology_profile) + ' (' + parCellSpanStr + ' cells)')
      : humanMorphology(s.morphology_profile);
    const morphKpiTip = 'Dominant morphological typology (isolating, agglutinative, or fusional).' +
      (hasParCellSpan ? (' Paradigm cells: ' + parCellSpanStr + ' (+' + String(s.paradigm_feature_gains || 0) + ' gains, −' + String(s.paradigm_feature_losses || 0) + ' losses).') : '');

    const kpis = [
      { label: 'Daughters', value: String(s.num_leaves ?? '—'), tip: 'Number of extant leaf languages in this simulated family.' },
      { label: 'Concepts', value: String(s.num_concepts ?? '—'), tip: 'Core vocabulary concepts tracked across the phylogeny.' },
      { label: 'Depth', value: fmtNum(s.root_depth_ky, 2) + ' ky', tip: 'Total phylogenetic root-to-tip depth in thousands of years (ky).' },
      { label: 'Morphology', value: morphKpiVal, tip: morphKpiTip },
      { label: 'Borrowings', value: pct(s.loan_fraction) + ' (' + String(s.loan_count || 0) + ')', tip: 'Share and count of leaf forms introduced via horizontal language contact.' },
      { label: 'Tone', value: tonalVal, tip: 'Whether lexical tone is present at the root or emerged via tonogenesis.' },
      { label: 'Reconstructible', value: pct(s.validated_target_rate), tip: 'Share of ancestral (node × concept) proto-forms uniquely identifiable from daughter languages alone.' }
    ];
    if (Array.isArray(s.stress_systems) && s.stress_systems.length) {
      const stressShort = s.stress_systems.map(humanStressSystem).join(' / ');
      const stressTrNote = (s.stress_transcribed_leaf_count !== null && s.stress_transcribed_leaf_count !== undefined)
        ? (' (' + String(s.stress_transcribed_leaf_count) + '/' + String(s.num_leaves ?? '?') + ' ˈ)')
        : '';
      const psNote = Number(s.prosody_shift_count || 0) > 0
        ? (' · ' + String(s.prosody_shift_count) + ' prosody shift' + (Number(s.prosody_shift_count) === 1 ? '' : 's'))
        : '';
      kpis.push({
        label: 'Stress',
        value: stressShort + stressTrNote,
        tip: 'Node stress systems across tree: ' + s.stress_systems.join(', ') + psNote + '.'
      });
    }
    if (Array.isArray(s.syllable_grammars) && s.syllable_grammars.length) {
      kpis.push({
        label: 'Syllables',
        value: s.syllable_grammars.join(' / '),
        tip: 'Distinct syllable grammars (max_onset, max_coda) across nodes in this family.'
      });
    }

    const kpiHtml = kpis.map((k, i) => (
      '<div title="' + esc(k.tip) + '" class="flex items-baseline gap-1.5 px-2.5 py-0.5 ' + (i > 0 ? 'sm:border-l sm:border-[var(--card-border)]' : '') + '">' +
      '<span class="text-[11px] text-[var(--muted-foreground)] whitespace-nowrap">' + esc(k.label) + '</span>' +
      '<span class="text-xs font-semibold font-mono tabular-nums text-[var(--foreground)] whitespace-nowrap">' + esc(k.value) + '</span>' +
      '</div>'
    )).join('');

    const tabs = [
      { id: 'phylo', label: '1. Phylogeny & Spatial Dispersal' },
      { id: 'concept', label: '2. Concept & Derivation Trace' },
      { id: 'paradigm', label: '3. Inflectional Paradigms' },
      { id: 'oracle', label: '4. Reconstructibility Oracle' }
    ];
    const hasRecons = Array.isArray(fam.reconstructions) && fam.reconstructions.length > 0;
    if (hasRecons) {
      tabs.push({
        id: 'recon',
        label: '5. Reconstruction' + (fam.reconstructions.length > 1 ? (' (' + fam.reconstructions.length + ' runs)') : '')
      });
    } else if (state.tab === 'recon') {
      state.tab = 'phylo';
    }

    const tabHtml = tabs.map(t => {
      const active = state.tab === t.id;
      return (
        '<button type="button" role="tab" id="sp-tab-' + t.id + '" data-tab="' + t.id + '" aria-selected="' + (active ? 'true' : 'false') + '" ' +
        'class="px-3.5 py-2 text-xs font-semibold">' + esc(t.label) + '</button>'
      );
    }).join('');

    const subtitleCore =
      esc(fam.family_id) + ' · ' + esc(humanPreset(fam.preset)) +
      ' · ' + esc(s.num_rules) + ' sound laws';
    const seedPill = !state.presentationMode
      ? ' <span class="ml-1 px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--muted-foreground)] font-mono text-[11px]" title="Simulation random seed and total logged events">seed ' + esc(fam.seed) + ' · ' + esc(s.num_events) + ' events</span>'
      : '';

    const presBtnCls = state.presentationMode
      ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]'
      : 'bg-[var(--card)] text-[var(--foreground)] border-[var(--border)] hover:bg-[var(--accent)]';

    const showThemeBtn = Boolean(window.__SYNTHPHYLO_STANDALONE__);
    const themeNow = currentStandaloneTheme();
    const themeBtnHtml = showThemeBtn
      ? '<button id="sp-theme-btn" type="button" aria-label="Switch color theme" title="Switch color theme" ' +
        'class="sp-btn px-2.5 py-1.5 rounded-md border border-[var(--border)] bg-[var(--card)] hover:bg-[var(--accent)] text-xs font-semibold text-[var(--foreground)] inline-flex items-center gap-1.5">' +
        (themeNow === 'dark'
          ? '<span aria-hidden="true">☀</span><span>Light</span>'
          : '<span aria-hidden="true">☾</span><span>Dark</span>') +
        '</button>'
      : '';

    const headerActionBtns =
      themeBtnHtml +
      '<button id="sp-presentation-btn" type="button" title="Toggle compact projector/demo layout and hide technical IDs" class="sp-btn px-2.5 py-1.5 rounded-md border text-xs font-semibold ' + presBtnCls + '">' +
      (state.presentationMode ? 'Exit Presentation' : 'Presentation View') +
      '</button>' +
      '<label class="sp-btn inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-[var(--border)] bg-[var(--card)] hover:bg-[var(--accent)] text-xs font-semibold text-[var(--foreground)] cursor-pointer">' +
      '  <span>Load JSON</span>' +
      '  <input id="sp-file-input" type="file" accept=".json,application/json" class="hidden" />' +
      '</label>';

    el.innerHTML =
      '<div class="flex flex-wrap items-center justify-between gap-2 pb-1">' +
      '  <div class="order-1 flex-1 min-w-0">' +
      '    <h1 class="text-base sm:text-lg font-bold text-[var(--foreground)] leading-snug" title="De-contaminated forward-simulated language family with known ground-truth history.">' + esc(document.title) + '</h1>' +
      '    <p class="hidden sm:block text-xs text-[var(--muted-foreground)]">' + subtitleCore + seedPill + '</p>' +
      '  </div>' +
      '  <button id="sp-mobile-header-btn" type="button" aria-expanded="' + (state.mobileHeaderOpen ? 'true' : 'false') + '" aria-controls="sp-header-actions" ' +
      '    class="sp-btn order-2 sm:hidden shrink-0 px-3 py-1.5 rounded-md border border-[var(--border)] bg-[var(--card)] hover:bg-[var(--accent)] text-xs font-semibold text-[var(--foreground)]">' +
      '    Info &amp; Actions <span aria-hidden="true">' + (state.mobileHeaderOpen ? '▴' : '▾') + '</span>' +
      '  </button>' +
      (state.families.length > 1
        ? '<div class="order-3 w-full sm:hidden min-w-0 max-w-full flex items-center gap-2">' +
          '  <label for="sp-family-select" class="text-xs font-semibold text-[var(--muted-foreground)] shrink-0">Family:</label>' +
          '  <select id="sp-family-select" aria-label="Select language family" class="flex-1 min-w-0 max-w-full w-full px-3 py-1.5 rounded-md border border-[var(--border)] bg-[var(--card)] text-xs font-semibold text-[var(--foreground)]">' + familySelectOptions + '</select>' +
          '</div>'
        : '') +
      '  <div id="sp-header-actions" class="order-4 sm:order-2 w-full sm:w-auto ' + (state.mobileHeaderOpen ? 'flex' : 'hidden') + ' sm:flex flex-wrap items-center gap-1.5 shrink-0 min-w-0">' +
      '    <p class="sm:hidden w-full text-xs text-[var(--muted-foreground)]">' + subtitleCore + seedPill + '</p>' +
      headerActionBtns +
      '  </div>' +
      '</div>' +
      (state.families.length > 1
        ? '<div class="hidden sm:flex flex-wrap items-center gap-1.5 pb-1" role="group" aria-label="Select language family">' +
          '  <span class="text-[11px] font-bold uppercase tracking-wider text-[var(--muted-foreground)] mr-0.5 select-none">Family (' + esc(state.familyIdx + 1) + '/' + esc(state.families.length) + '):</span>' +
          switcherButtons +
          '</div>'
        : '') +
      (!state.presentationMode
        ? '<div class="' + (state.mobileHeaderOpen ? 'flex' : 'hidden') + ' sm:flex flex-wrap items-center gap-y-1 bg-[var(--card)] border border-[var(--card-border)] rounded-lg px-1.5 py-1.5 mb-1">' + kpiHtml + '</div>'
        : '') +
      '<div id="sp-tablist" role="tablist" aria-label="Inspector sections" class="sp-tablist items-end border-b border-[var(--border)]">' + tabHtml + '</div>';

    if (state.tabUserChanged) {
      state.tabUserChanged = false;
      const activeTabEl = el.querySelector('[role="tab"][aria-selected="true"]');
      if (activeTabEl && typeof activeTabEl.scrollIntoView === 'function') {
        try {
          activeTabEl.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        } catch (_) {}
      }
    }

    const mobHeaderBtn = document.getElementById('sp-mobile-header-btn');
    if (mobHeaderBtn) {
      mobHeaderBtn.addEventListener('click', () => {
        state.mobileHeaderOpen = !state.mobileHeaderOpen;
        renderHeader();
      });
    }

    const famSelect = document.getElementById('sp-family-select');
    if (famSelect) {
      famSelect.addEventListener('change', () => {
        const idx = Number(famSelect.value);
        if (!Number.isNaN(idx) && idx !== state.familyIdx) {
          state.familyIdx = idx;
          initFamilyDefaults(curFam());
          renderAll();
        }
      });
    }

    const themeBtn = document.getElementById('sp-theme-btn');
    if (themeBtn) {
      themeBtn.addEventListener('click', () => {
        const nextMode = currentStandaloneTheme() === 'dark' ? 'light' : 'dark';
        if (typeof window.__setSynthPhyloTheme === 'function') {
          window.__setSynthPhyloTheme(nextMode);
        }
      });
    }

    el.querySelectorAll('[data-fam-idx]').forEach(btn => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.getAttribute('data-fam-idx'));
        if (idx !== state.familyIdx) {
          state.familyIdx = idx;
          initFamilyDefaults(curFam());
          renderAll();
        }
      });
    });

    const tabBtns = Array.from(el.querySelectorAll('[data-tab]'));
    function activateTab(tabId, focusTab) {
      stopPlayback();
      state.tab = tabId;
      state.tabUserChanged = true;
      renderAll();
      if (focusTab) {
        const nextBtn = document.getElementById('sp-tab-' + tabId);
        if (nextBtn && typeof nextBtn.focus === 'function') nextBtn.focus();
      }
    }
    tabBtns.forEach((btn, idx) => {
      btn.addEventListener('click', () => {
        activateTab(btn.getAttribute('data-tab'), false);
      });
      btn.addEventListener('keydown', ev => {
        let nextIdx = -1;
        if (ev.key === 'ArrowRight') nextIdx = (idx + 1) % tabBtns.length;
        else if (ev.key === 'ArrowLeft') nextIdx = (idx - 1 + tabBtns.length) % tabBtns.length;
        else if (ev.key === 'Home') nextIdx = 0;
        else if (ev.key === 'End') nextIdx = tabBtns.length - 1;
        if (nextIdx >= 0) {
          ev.preventDefault();
          activateTab(tabBtns[nextIdx].getAttribute('data-tab'), true);
        }
      });
    });

    const presBtn = document.getElementById('sp-presentation-btn');
    if (presBtn) {
      presBtn.addEventListener('click', () => {
        state.presentationMode = !state.presentationMode;
        if (state.presentationMode) state.showTechIds = false;
        renderAll();
      });
    }

    const fileInput = document.getElementById('sp-file-input');
    if (fileInput) {
      fileInput.addEventListener('change', ev => {
        const file = ev.target.files && ev.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          try {
            const parsed = JSON.parse(String(reader.result || '{}'));
            const incoming = Array.isArray(parsed && parsed.families)
              ? parsed.families
              : (parsed && typeof parsed === 'object' && parsed.family_id ? [parsed] : []);
            const valid = incoming.filter(
              f => f && typeof f === 'object' && f.family_id && f.tree && Array.isArray(f.tree.nodes)
            );
            if (!valid.length || valid.length !== incoming.length) {
              alert('JSON file does not contain a valid SynthPhylo inspector family payload (requires family_id and tree.nodes).');
              return;
            }
            const startIdx = state.families.length;
            valid.forEach(f => state.families.push(f));
            state.familyIdx = startIdx;
            initFamilyDefaults(curFam());
            renderAll();
          } catch (err) {
            alert('Failed to parse JSON: ' + err.message);
          } finally {
            fileInput.value = '';
          }
        };
        reader.readAsText(file);
      });
    }
  }

  // -------------------------------------------------------------------------
  // TAB 1: Phylogeny × Spatial Dispersal & Chronological Sound Laws
  // -------------------------------------------------------------------------
  function buildCladogramSvg(fam) {
    const nodes = fam.tree.nodes || [];
    const branches = fam.tree.branches || [];
    const leaves = nodes.filter(n => n.is_leaf);
    const nLeaves = Math.max(2, leaves.length);
    const maxT = Math.max(0.1, Number(fam.tree.root_depth_ky || 1));

    const W = 680;
    const rowH = Math.max(30, Math.min(40, Math.floor(420 / nLeaves)));
    const rootNode = nodes.find(n => n.is_root) || nodes.find(n => n.id === fam.tree.root_id);
    const rootNodeLabel = rootNode ? String(rootNode.id || '') : '';
    const padL = Math.min(180, Math.max(44, Math.ceil(rootNodeLabel.length * 7.5 + 18)));
    const padR = 88, padT = 28, padB = 38;
    const plotW = W - padL - padR;
    const plotH = Math.max(150, (nLeaves - 1) * rowH);
    const H = padT + plotH + padB;

    const xOf = t => padL + (t / maxT) * plotW;
    const yOf = yOrder => padT + (nLeaves === 1 ? plotH / 2 : (yOrder / (nLeaves - 1)) * plotH);

    const nodeById = {};
    nodes.forEach(n => { nodeById[n.id] = n; });

    const cFg = cssVar('--foreground', '#111');
    const cMuted = cssVar('--muted-foreground', '#666');
    const cBorder = cssVar('--border', '#ccc');
    const cPrimary = cssVar('--primary', '#1d4ed8');
    const cWarn = cssVar('--warning', '#b45309');
    const cLoan = cssVar('--chart-4', '#7e22ce');
    const cChart1 = cssVar('--chart-1', '#1d4ed8');
    const cCard = cssVar('--card', '#fff');

    const haloStyle = 'paint-order:stroke;stroke:' + cCard + ';stroke-width:3.5px;stroke-linejoin:round;';

    const svgMinCls = state.mobileTreeFit ? 'min-w-0 sm:min-w-[600px]' : 'min-w-[600px]';
    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto ' + svgMinCls + ' select-none" role="img" aria-label="Time-calibrated cladogram">';
    svg += '<defs>' +
      '<marker id="sp-clado-loan-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="' + cLoan + '" /></marker>' +
      '</defs>';

    // Time grid & axis ticks
    const nTicks = 5;
    for (let i = 0; i <= nTicks; i++) {
      const tVal = (maxT * i) / nTicks;
      const x = xOf(tVal).toFixed(1);
      svg += '<line x1="' + x + '" y1="' + (padT - 8) + '" x2="' + x + '" y2="' + (padT + plotH + 8) + '" stroke="' + cBorder + '" stroke-width="1" stroke-dasharray="3 3" opacity="0.55" />';
      svg += '<text x="' + x + '" y="' + (H - 12) + '" text-anchor="middle" font-size="11.5" fill="' + cMuted + '">' + tVal.toFixed(1) + ' ky</text>';
    }

    // Active time scrubber line
    const scrubX = xOf(Math.min(maxT, Math.max(0, state.timeKy))).toFixed(1);
    svg += '<line x1="' + scrubX + '" y1="' + (padT - 12) + '" x2="' + scrubX + '" y2="' + (padT + plotH + 10) + '" stroke="' + cPrimary + '" stroke-width="1.6" stroke-dasharray="4 2" opacity="0.85" />';

    // Precompute geometry for collision-free branch rule & internal node label placement
    const hlines = [];
    const vlines = [];
    const nodeDots = [];
    const placedBoxes = [];

    nodes.forEach(n => {
      const cx = xOf(n.t_end_ky);
      const cy = yOf(n.y_order);
      const selected = state.selectedNodeId === n.id;
      const r = selected ? 6.5 : (n.is_leaf ? 4.8 : 5.0);
      nodeDots.push({ id: n.id, cx, cy, r });
      if (n.is_leaf) {
        const toneMark = (n.tones && Object.keys(n.tones).length) ? ' ♪' : '';
        const stressMark = n.stress_transcribed === true ? ' ˈ' : '';
        const w = Math.max(20, String(n.id + toneMark + stressMark).length * 7.2);
        placedBoxes.push({ x1: cx + 9, y1: cy - 7, x2: cx + 9 + w, y2: cy + 6 });
      } else if (n.is_root) {
        const w = Math.max(20, String(n.id).length * 7.2);
        placedBoxes.push({ x1: cx - 9 - w, y1: cy - 7, x2: cx - 9, y2: cy + 6 });
      }
    });

    branches.forEach(b => {
      const p = nodeById[b.parent_id];
      const c = nodeById[b.child_id];
      if (!p || !c) return;
      const x1 = xOf(b.t_start_ky);
      const y1 = yOf(p.y_order);
      const x2 = xOf(b.t_end_ky);
      const y2 = yOf(c.y_order);
      hlines.push({ bid: b.id, x1, x2, y: y2 });
      vlines.push({ bid: b.id, x: x1, y1: Math.min(y1, y2), y2: Math.max(y1, y2) });
    });

    function makeCladoBox(x, yBase, w, anchor) {
      const x1 = anchor === 'end' ? (x - w) : (anchor === 'middle' ? (x - w * 0.5) : x);
      return { x1, y1: yBase - 10, x2: x1 + w, y2: yBase + 2 };
    }

    function scoreCladoBox(box, skipNodeId) {
      let score = 0;
      if (box.x1 < 4 || box.x2 > W - 4 || box.y1 < 8 || box.y2 > H - 20) score += 50;
      for (let i = 0; i < placedBoxes.length; i++) {
        const pb = placedBoxes[i];
        if (box.x1 - 2 < pb.x2 && box.x2 + 2 > pb.x1 && box.y1 - 2 < pb.y2 && box.y2 + 2 > pb.y1) {
          score += 100;
        }
      }
      for (let i = 0; i < hlines.length; i++) {
        const hl = hlines[i];
        if (box.x1 < hl.x2 + 1 && box.x2 > hl.x1 - 1 && box.y1 < hl.y + 2 && box.y2 > hl.y - 2) {
          score += 40;
        }
      }
      for (let i = 0; i < vlines.length; i++) {
        const vl = vlines[i];
        if (box.x1 < vl.x + 2 && box.x2 > vl.x - 2 && box.y1 < vl.y2 + 1 && box.y2 > vl.y1 - 1) {
          score += 40;
        }
      }
      for (let i = 0; i < nodeDots.length; i++) {
        const dot = nodeDots[i];
        if (dot.id === skipNodeId) continue;
        if (box.x1 < dot.cx + dot.r + 2 && box.x2 > dot.cx - dot.r - 2 && box.y1 < dot.cy + dot.r + 2 && box.y2 > dot.cy - dot.r - 2) {
          score += 60;
        }
      }
      return score;
    }

    // Branches (rectangular elbows)
    branches.forEach(b => {
      const p = nodeById[b.parent_id];
      const c = nodeById[b.child_id];
      if (!p || !c) return;
      const x1 = xOf(b.t_start_ky);
      const y1 = yOf(p.y_order);
      const x2 = xOf(b.t_end_ky);
      const y2 = yOf(c.y_order);
      const rate = Number(b.rate_mult || 1.0);
      const sw = Math.max(1.5, Math.min(5.0, 1.4 + rate * 1.4));
      const selected = state.selectedBranchId === b.id;
      const isJump = Boolean(b.island_jump);
      const isIslandClade = Boolean(c.is_island || isJump);
      const stroke = selected ? cPrimary : (isIslandClade ? cWarn : cChart1);
      const d = 'M ' + x1.toFixed(1) + ' ' + y1.toFixed(1) + ' L ' + x1.toFixed(1) + ' ' + y2.toFixed(1) + ' L ' + x2.toFixed(1) + ' ' + y2.toFixed(1);

      svg += '<g class="sp-branch-grp">';
      svg += '<path d="' + d + '" fill="none" stroke="' + stroke + '" stroke-width="' + (selected ? sw + 1.5 : sw).toFixed(1) + '"' +
        (isJump && !selected ? ' stroke-dasharray="6 2.5"' : '') +
        ' opacity="' + (selected ? '1' : '0.84') + '" class="sp-branch-vis" />';

      // Wide invisible hit targets for easy clicking and touch tapping (elbow + horizontal line)
      const morphTipParts = [];
      if (Number(b.paradigm_cells_gained || 0) > 0) morphTipParts.push('+' + b.paradigm_cells_gained + ' cells');
      if (Number(b.paradigm_cells_lost || 0) > 0) morphTipParts.push('−' + b.paradigm_cells_lost + ' cells');
      if (Number(b.paradigm_class_splits || 0) > 0) morphTipParts.push(b.paradigm_class_splits + ' class split' + (Number(b.paradigm_class_splits) === 1 ? '' : 's'));
      const psList = Array.isArray(b.prosody_shifts) ? b.prosody_shifts : [];
      if (psList.length) morphTipParts.push('Prosody: ' + psList.map(ps => ps.summary).join('; '));
      const teList = Array.isArray(b.tail_events) ? b.tail_events : [];
      if (teList.length) morphTipParts.push('WALS tails: ' + teList.map(te => te.tag).join(', '));
      const branchTitle = esc('Click to inspect ' + b.parent_id + ' → ' + b.child_id + ' | ' + b.rule_count + ' sound laws | sound-change rate rₑ=' + fmtNum(rate, 2) + (morphTipParts.length ? (' | ' + morphTipParts.join(', ')) : '') + (isJump ? ' | Island jump dispersal' : (isIslandClade ? ' | Island clade' : '')));
      svg += '<path data-branch-id="' + esc(b.id) + '" d="' + d + '" fill="none" stroke="transparent" stroke-width="16" class="cursor-pointer">' +
        '<title>' + branchTitle + '</title></path>';
      svg += '<line data-branch-id="' + esc(b.id) + '" x1="' + x1.toFixed(1) + '" y1="' + y2.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" stroke="transparent" stroke-width="16" stroke-linecap="round" class="cursor-pointer">' +
        '<title>' + branchTitle + '</title></line>';
      if (psList.length && (x2 - x1) >= 18) {
        const psX = x1 + (x2 - x1) * 0.25;
        const cPs = cssVar('--chart-6', '#0369a1');
        svg += '<polygon points="' + psX.toFixed(1) + ',' + (y2 - 4.5).toFixed(1) + ' ' + (psX + 4.5).toFixed(1) + ',' + y2.toFixed(1) + ' ' + psX.toFixed(1) + ',' + (y2 + 4.5).toFixed(1) + ' ' + (psX - 4.5).toFixed(1) + ',' + y2.toFixed(1) + '" fill="' + cPs + '" stroke="' + cCard + '" stroke-width="1" class="pointer-events-none" />';
      }
      svg += '</g>';

      const spanW = x2 - x1;
      if (b.rule_count > 0 && spanW >= 32) {
        const mxNum = (x1 + x2) / 2;
        const ruleLbl = spanW >= 90
          ? (esc(b.rule_count) + (Number(b.rule_count) === 1 ? ' rule' : ' rules'))
          : (esc(b.rule_count) + 'R');
        const rawRuleTxt = spanW >= 90
          ? (String(b.rule_count) + (Number(b.rule_count) === 1 ? ' rule' : ' rules'))
          : (String(b.rule_count) + 'R');
        const ruleW = Math.max(16, rawRuleTxt.length * 6.8);
        const pLblW = Math.max(20, String(p.id || '').length * 7.0);
        const isCloseLowerChild =
          !p.is_root &&
          y2 > y1 &&
          (y2 - y1) < 24 &&
          (spanW < 110 || (mxNum - ruleW * 0.5) < (x1 + pLblW + 14));

        const yAbove = y2 - 6;
        const yBelow = y2 + 13;
        const boxAbove = makeCladoBox(mxNum, yAbove, ruleW, 'middle');
        const boxBelow = makeCladoBox(mxNum, yBelow, ruleW, 'middle');
        const scoreAbove = scoreCladoBox(boxAbove, null);
        const scoreBelow = scoreCladoBox(boxBelow, null);

        let chosenY = yAbove;
        let chosenBox = boxAbove;
        if (isCloseLowerChild) {
          if (scoreBelow <= scoreAbove) {
            chosenY = yBelow;
            chosenBox = boxBelow;
          }
        } else if (scoreBelow < scoreAbove) {
          chosenY = yBelow;
          chosenBox = boxBelow;
        }
        placedBoxes.push(chosenBox);
        svg += '<text x="' + mxNum.toFixed(1) + '" y="' + chosenY.toFixed(1) + '" text-anchor="middle" font-size="11.5" fill="' + (selected ? cPrimary : cMuted) + '" style="' + haloStyle + '" class="pointer-events-none">' + ruleLbl + '</text>';
      }
    });

    // Optional contemporaneous loan arcs with directional arrowheads
    if (state.showLoanArcs && fam.loans && fam.loans.length) {
      fam.loans.forEach(ln => {
        const recNode = nodeById[ln.recipient_node_id];
        const donNode = ln.donor_node_id ? nodeById[ln.donor_node_id] : null;
        if (!recNode || !donNode) return;
        const lx = xOf(Math.min(maxT, Math.max(0, ln.time_ky)));
        const yRec = yOf(recNode.y_order);
        const yDon = yOf(donNode.y_order);
        const ctrlX = lx + (yDon < yRec ? 22 : -22);
        const midY = (yRec + yDon) / 2;
        const connected =
          state.selectedNodeId === ln.recipient_node_id ||
          state.selectedNodeId === ln.donor_node_id ||
          state.selectedBranchId === ln.branch_id;
        // Stop arrow slightly short of the recipient branch line so arrowhead is crisp
        const dySign = yRec >= yDon ? 1 : -1;
        const endY = yRec - dySign * 4;
        const pathD = 'M ' + lx.toFixed(1) + ' ' + yDon.toFixed(1) + ' Q ' + ctrlX.toFixed(1) + ' ' + midY.toFixed(1) + ' ' + lx.toFixed(1) + ' ' + endY.toFixed(1);
        svg += '<path d="' + pathD + '" fill="none" stroke="' + cLoan + '" stroke-width="' + (connected ? '2.4' : '1.5') + '" stroke-dasharray="4 3" opacity="' + (connected ? '1' : '0.55') + '" marker-end="url(#sp-clado-loan-arrow)">' +
          '<title>' + esc('Borrowing: ' + ln.donor_node_id + ' → ' + ln.recipient_node_id + ' @ ' + fmtNum(ln.time_ky, 2) + ' ky (' + (ln.concepts || []).join(', ') + ')') + '</title></path>';
      });
    }

    // Nodes with collision-free internal labels (polytomy gap-aware + short-branch fallback)
    nodes.forEach(n => {
      const cx = xOf(n.t_end_ky);
      const cy = yOf(n.y_order);
      const selected = state.selectedNodeId === n.id;
      const isJump = Boolean(n.geo && n.geo.island_jump);
      const isIsland = Boolean(n.is_island || isJump);
      const r = selected ? 6.5 : (n.is_leaf ? 4.8 : 5.0);
      const fill = selected ? cPrimary : (isIsland ? (n.is_leaf || isJump ? cWarn : cCard) : (n.is_leaf ? cChart1 : cCard));
      const stroke = selected ? cFg : (isIsland ? cWarn : cChart1);

      const nodeTipParts = [
        't=' + fmtNum(n.t_end_ky, 2) + ' ky',
        (n.inventory || []).length + ' phonemes'
      ];
      if (n.stress_system) nodeTipParts.push('stress=' + n.stress_system);
      if (n.syllable_grammar) {
        nodeTipParts.push('syllables=' + (n.syllable_grammar.label || '') + ' (' + n.syllable_grammar.max_onset + ',' + n.syllable_grammar.max_coda + ')');
      }
      if (n.is_leaf && n.stress_transcribed !== undefined) {
        nodeTipParts.push(n.stress_transcribed ? 'ˈ transcribed' : 'stress unmarked');
      }
      if (isIsland) nodeTipParts.push('island clade');
      const nodeTip = esc('Click to inspect ' + n.id + ' (' + nodeTipParts.join(', ') + ')');
      svg += '<g class="sp-node-grp">';
      svg += '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="' + r + '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="2" class="sp-node-vis pointer-events-none" />';
      svg += '<circle data-node-id="' + esc(n.id) + '" cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="15" fill="transparent" class="cursor-pointer">' +
        '<title>' + nodeTip + '</title></circle>';

      if (n.is_leaf) {
        const toneMark = (n.tones && Object.keys(n.tones).length) ? ' ♪' : '';
        const stressMark = n.stress_transcribed === true ? ' ˈ' : '';
        svg += '<text data-node-id="' + esc(n.id) + '" x="' + (cx + 9).toFixed(1) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="start" font-size="12" font-weight="' + (selected ? '700' : '500') + '" fill="' + (selected ? cPrimary : cFg) + '" style="' + haloStyle + '" class="sp-node-lbl cursor-pointer">' + esc(n.id + toneMark + stressMark) + '</text>';
      } else if (n.is_root) {
        svg += '<text data-node-id="' + esc(n.id) + '" x="' + (cx - 9).toFixed(1) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="end" font-size="12" font-weight="' + (selected ? '700' : '600') + '" fill="' + (selected ? cPrimary : cMuted) + '" style="' + haloStyle + '" class="sp-node-lbl cursor-pointer">' + esc(n.id) + '</text>';
      } else {
        const nodeLblW = Math.max(20, String(n.id || '').length * 7.0);
        const childNodes = (n.children || []).map(cid => nodeById[cid]).filter(Boolean);
        const childYs = childNodes.map(cn => yOf(cn.y_order));
        const hasMiddleBranch = childYs.some(y => Math.abs(y - cy) < 12);
        const aboveGaps = childYs.filter(y => y < cy - 0.5).map(y => cy - y);
        const belowGaps = childYs.filter(y => y > cy + 0.5).map(y => y - cy);
        const gapAbove = aboveGaps.length ? Math.min(...aboveGaps) : Infinity;
        const gapBelow = belowGaps.length ? Math.min(...belowGaps) : Infinity;
        const crowdedRightChild = childNodes.some(cn => {
          const dcx = xOf(cn.t_end_ky) - cx;
          const dcy = Math.abs(yOf(cn.y_order) - cy);
          return dcx >= 0 && dcx < (nodeLblW + 16) && dcy < 22;
        });

        let cands;
        if (hasMiddleBranch) {
          const prefY = gapBelow >= gapAbove ? (cy + 14) : (cy - 8);
          const altY = gapBelow >= gapAbove ? (cy - 8) : (cy + 14);
          cands = [
            { x: cx + 8, y: prefY, anchor: 'start' },
            { x: cx + 8, y: altY, anchor: 'start' },
            { x: cx - 8, y: cy - 8, anchor: 'end' },
            { x: cx - 8, y: cy + 14, anchor: 'end' }
          ];
        } else if (crowdedRightChild) {
          cands = [
            { x: cx - 8, y: cy - 8, anchor: 'end' },
            { x: cx - 8, y: cy + 14, anchor: 'end' },
            { x: cx + 8, y: cy + 3, anchor: 'start' },
            { x: cx + 8, y: cy - 8, anchor: 'start' },
            { x: cx + 8, y: cy + 14, anchor: 'start' }
          ];
        } else {
          cands = [
            { x: cx + 8, y: cy + 3, anchor: 'start' },
            { x: cx - 8, y: cy - 8, anchor: 'end' },
            { x: cx - 8, y: cy + 14, anchor: 'end' },
            { x: cx + 8, y: cy - 8, anchor: 'start' },
            { x: cx + 8, y: cy + 14, anchor: 'start' }
          ];
        }

        let best = cands[0];
        let bestBox = makeCladoBox(best.x, best.y, nodeLblW, best.anchor);
        let bestScore = scoreCladoBox(bestBox, n.id);
        for (let ci = 1; ci < cands.length && bestScore > 0; ci++) {
          const cand = cands[ci];
          const box = makeCladoBox(cand.x, cand.y, nodeLblW, cand.anchor);
          const sc = scoreCladoBox(box, n.id);
          if (sc < bestScore) {
            best = cand;
            bestBox = box;
            bestScore = sc;
          }
        }
        placedBoxes.push(bestBox);
        svg += '<text data-node-id="' + esc(n.id) + '" x="' + best.x.toFixed(1) + '" y="' + best.y.toFixed(1) + '" text-anchor="' + best.anchor + '" font-size="11.5" font-weight="' + (selected ? '700' : '500') + '" fill="' + (selected ? cPrimary : cMuted) + '" style="' + haloStyle + '" class="sp-node-lbl cursor-pointer">' + esc(n.id) + '</text>';
      }
      svg += '</g>';
    });

    svg += '</svg>';
    return svg;
  }

  // Deterministic 2D label collision repulsion (~50 iterations, <1 ms)
  function relaxGeoLabels(items, bounds) {
    const n = items.length;
    if (!n) return [];

    let avgX = 0, avgY = 0;
    items.forEach(it => { avgX += it.ax; avgY += it.ay; });
    avgX /= n;
    avgY /= n;

    const boxes = items.map((it, idx) => {
      const charW = it.isHomeland ? 6.6 : 7.4;
      const w = Math.max(24, String(it.label || '').length * charW + 10);
      const h = it.isHomeland ? 14 : 16;
      let dx = it.ax - avgX;
      let dy = it.ay - avgY;
      const dist = Math.hypot(dx, dy);
      if (dist < 1e-3) {
        const angle = (idx / Math.max(1, n)) * Math.PI * 2 + 0.35;
        dx = Math.cos(angle);
        dy = Math.sin(angle);
      } else {
        dx /= dist;
        dy /= dist;
      }
      return {
        idx,
        ax: it.ax,
        ay: it.ay,
        dotR: it.dotR || 6,
        x: it.ax + dx * 16,
        y: it.ay + dy * 16,
        w,
        h,
        label: it.label,
        selected: it.selected,
        isHomeland: Boolean(it.isHomeland)
      };
    });

    const pad = 4;
    function clampBox(box) {
      box.x = Math.max(bounds.minX + box.w * 0.5, Math.min(bounds.maxX - box.w * 0.5, box.x));
      box.y = Math.max(bounds.minY + box.h * 0.5, Math.min(bounds.maxY - box.h * 0.5, box.y));
    }
    function repelPairs(factor) {
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const a = boxes[i], b = boxes[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const minX = (a.w + b.w) * 0.5 + pad;
          const minY = (a.h + b.h) * 0.5 + pad;
          const ox = minX - Math.abs(dx);
          const oy = minY - Math.abs(dy);
          if (ox > 0 && oy > 0) {
            if (ox < oy) {
              const push = ox * factor * (dx >= 0 ? 1 : -1);
              a.x -= push;
              b.x += push;
            } else {
              const push = oy * factor * (dy >= 0 ? 1 : -1);
              a.y -= push;
              b.y += push;
            }
          }
        }
      }
    }
    function repelDots(factor) {
      for (let i = 0; i < n; i++) {
        const box = boxes[i];
        for (let j = 0; j < n; j++) {
          const dot = items[j];
          const clearR = (dot.dotR || 6) + 7;
          const nearX = Math.max(box.x - box.w * 0.5, Math.min(dot.ax, box.x + box.w * 0.5));
          const nearY = Math.max(box.y - box.h * 0.5, Math.min(dot.ay, box.y + box.h * 0.5));
          let dx = box.x - dot.ax;
          let dy = box.y - dot.ay;
          const distEdge = Math.hypot(nearX - dot.ax, nearY - dot.ay);
          if (distEdge < clearR) {
            const dCenter = Math.hypot(dx, dy);
            if (dCenter < 1e-3) {
              const ang = (i * 1.618 + j * 0.7) * Math.PI;
              dx = Math.cos(ang);
              dy = Math.sin(ang);
            } else {
              dx /= dCenter;
              dy /= dCenter;
            }
            const push = (clearR - distEdge) * factor;
            box.x += dx * push;
            box.y += dy * push;
          }
        }
      }
    }

    for (let iter = 0; iter < 50; iter++) {
      // 1. Pairwise AABB repulsion between label boxes
      repelPairs(0.52);
      // 2. Soft repulsion between every label box and every lineage dot
      repelDots(0.45);
      // 3. Gentle spring pull toward ideal distance 14 px from anchor + clamp to bounds
      for (let i = 0; i < n; i++) {
        const box = boxes[i];
        const dx = box.x - box.ax;
        const dy = box.y - box.ay;
        const dist = Math.hypot(dx, dy);
        if (dist > 14) {
          const pull = (dist - 14) * 0.08;
          box.x -= (dx / dist) * pull;
          box.y -= (dy / dist) * pull;
        }
        clampBox(box);
      }
    }

    // 3 repulsion-only cleanup passes (no spring pull) to eliminate residual overlaps
    for (let clean = 0; clean < 3; clean++) {
      repelDots(0.55);
      repelPairs(0.55);
      for (let i = 0; i < n; i++) clampBox(boxes[i]);
    }

    return boxes;
  }

  function buildGeoMapSvg(fam) {
    const nodes = fam.tree.nodes || [];
    const branches = fam.tree.branches || [];
    const nodeById = {};
    nodes.forEach(n => { nodeById[n.id] = n; });

    const radius = Number((fam.geography_domain && fam.geography_domain.radius) || 10.0);
    const tNow = Number(state.timeKy || 0);
    const W = state.mapExpanded ? 960 : 640;
    const H = state.mapExpanded ? 540 : 520;
    const pad = 16;
    const plotW = W - pad * 2;
    const plotH = H - pad * 2 - 22;
    const cx0 = W / 2;
    const cy0 = pad + plotH / 2;

    // Bounding box over ALL tree nodes + (0,0) homeland so camera stays steady during scrubbing/Play
    let minX = 0, maxX = 0, minY = 0, maxY = 0;
    nodes.forEach(n => {
      if (!n.geo) return;
      if (n.geo.x < minX) minX = n.geo.x;
      if (n.geo.x > maxX) maxX = n.geo.x;
      if (n.geo.y < minY) minY = n.geo.y;
      if (n.geo.y > maxY) maxY = n.geo.y;
    });

    let worldCx = 0, worldCy = 0, baseScale = 1;
    if (state.geoViewMode === 'world') {
      worldCx = 0;
      worldCy = 0;
      baseScale = (Math.min(plotW, plotH) * 0.45) / radius;
    } else {
      const rawSpanX = Math.max(2.5, maxX - minX);
      const rawSpanY = Math.max(2.5, maxY - minY);
      const padSpanX = rawSpanX * 1.36;
      const padSpanY = rawSpanY * 1.36;
      worldCx = (minX + maxX) * 0.5;
      worldCy = (minY + maxY) * 0.5;
      baseScale = Math.min(plotW / padSpanX, plotH / padSpanY);
    }

    const scale = baseScale * Math.max(0.4, Math.min(6.0, state.geoZoom));
    const sx = x => cx0 + (x - worldCx) * scale + state.geoPanX;
    const sy = y => cy0 - (y - worldCy) * scale + state.geoPanY;

    const cFg = cssVar('--foreground', '#111');
    const cMuted = cssVar('--muted-foreground', '#666');
    const cBorder = cssVar('--border', '#ccc');
    const cPrimary = cssVar('--primary', '#1d4ed8');
    const cWarn = cssVar('--warning', '#b45309');
    const cLoan = cssVar('--chart-4', '#7e22ce');
    const cChart2 = cssVar('--chart-2', '#0f766e');
    const cCard = cssVar('--card', '#fff');
    const haloStyle = 'paint-order:stroke;stroke:' + cCard + ';stroke-width:3.5px;stroke-linejoin:round;';

    // Selected lineage ancestor branches for full root-to-node trail highlighting
    const selPathNodes = state.selectedNodeId ? getAncestorPath(fam, state.selectedNodeId) : [];
    const selPathBranches = new Set();
    for (let i = 1; i < selPathNodes.length; i++) {
      selPathBranches.add(selPathNodes[i - 1].id + '->' + selPathNodes[i].id);
    }

    // Compute active lineages at tNow
    const activeLineages = [];
    if (tNow <= 1e-6) {
      const rNode = nodeById[fam.tree.root_id];
      if (rNode && rNode.geo) {
        activeLineages.push({
          id: rNode.id, branchId: null, x: rNode.geo.x, y: rNode.geo.y,
          isolation: rNode.geo.isolation, jump: false, isIsland: Boolean(rNode.is_island)
        });
      }
    } else {
      branches.forEach(b => {
        const p = nodeById[b.parent_id];
        const c = nodeById[b.child_id];
        if (!p || !c || !p.geo || !c.geo) return;
        const eps = 1e-5;
        const isFinalLeaf = b.is_terminal && tNow >= b.t_end_ky - eps;
        if ((tNow >= b.t_start_ky - eps && tNow <= b.t_end_ky + eps) || isFinalLeaf) {
          const frac = b.duration_ky > 0 ? Math.max(0, Math.min(1, (tNow - b.t_start_ky) / b.duration_ky)) : 1;
          const x = p.geo.x + frac * (c.geo.x - p.geo.x);
          const y = p.geo.y + frac * (c.geo.y - p.geo.y);
          const iso = p.geo.isolation + frac * (c.geo.isolation - p.geo.isolation);
          const isIsland = Boolean(c.is_island || b.island_jump || (c.geo && c.geo.island_jump));
          activeLineages.push({
            id: c.id, branchId: b.id, x, y, isolation: iso,
            jump: Boolean(b.island_jump), isIsland
          });
        }
      });
    }

    let svg = '<svg id="sp-geo-svg" viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto select-none cursor-grab" role="img" aria-label="Spatial dispersal and geographic isolation map">';
    svg += '<defs>' +
      '<clipPath id="sp-geo-clip"><rect x="' + pad + '" y="' + pad + '" width="' + plotW + '" height="' + plotH + '" rx="6" /></clipPath>' +
      '<marker id="sp-geo-loan-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="' + cLoan + '" /></marker>' +
      '<marker id="sp-geo-jump-arrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">' +
      '<path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="' + cWarn + '" /></marker>' +
      '</defs>';

    // Subtle framed canvas
    svg += '<rect x="' + pad + '" y="' + pad + '" width="' + plotW + '" height="' + plotH + '" rx="6" fill="var(--content)" stroke="' + cBorder + '" stroke-width="1" />';

    svg += '<g clip-path="url(#sp-geo-clip)">';

    // Habitat boundary rings & crosshairs anchored at (0,0) homeland
    const ox = sx(0), oy = sy(0);
    const rOuterPx = radius * scale;
    const rMainPx = radius * 0.62 * scale;
    svg += '<circle cx="' + ox.toFixed(1) + '" cy="' + oy.toFixed(1) + '" r="' + rOuterPx.toFixed(1) + '" fill="none" stroke="' + cBorder + '" stroke-width="1.5" opacity="0.85" />';
    svg += '<circle cx="' + ox.toFixed(1) + '" cy="' + oy.toFixed(1) + '" r="' + rMainPx.toFixed(1) + '" fill="none" stroke="' + cBorder + '" stroke-width="1.1" stroke-dasharray="5 4" opacity="0.7" />';
    svg += '<line x1="' + (ox - rOuterPx).toFixed(1) + '" y1="' + oy.toFixed(1) + '" x2="' + (ox + rOuterPx).toFixed(1) + '" y2="' + oy.toFixed(1) + '" stroke="' + cBorder + '" stroke-width="1" opacity="0.3" />';
    svg += '<line x1="' + ox.toFixed(1) + '" y1="' + (oy - rOuterPx).toFixed(1) + '" x2="' + ox.toFixed(1) + '" y2="' + (oy + rOuterPx).toFixed(1) + '" stroke="' + cBorder + '" stroke-width="1" opacity="0.3" />';

    // Scale labels inside viewport
    if (ox + rMainPx > pad + 20 && ox + rMainPx < W - pad - 10 && oy > pad + 18 && oy < pad + plotH - 10) {
      svg += '<text x="' + (ox + rMainPx - 4).toFixed(1) + '" y="' + (oy - 5).toFixed(1) + '" text-anchor="end" font-size="10.5" fill="' + cMuted + '" opacity="0.75">Mainland R=' + (radius * 0.62).toFixed(1) + '</text>';
    }

    // Migration trails up to tNow
    branches.forEach(b => {
      const p = nodeById[b.parent_id];
      const c = nodeById[b.child_id];
      if (!p || !c || !p.geo || !c.geo) return;
      if (tNow < b.t_start_ky) return;
      const frac = b.duration_ky > 0 ? Math.max(0, Math.min(1, (tNow - b.t_start_ky) / b.duration_ky)) : 1;
      const ex = p.geo.x + frac * (c.geo.x - p.geo.x);
      const ey = p.geo.y + frac * (c.geo.y - p.geo.y);
      const x1 = sx(p.geo.x), y1 = sy(p.geo.y);
      const x2 = sx(ex), y2 = sy(ey);
      const onSelPath = selPathBranches.has(b.id) || state.selectedBranchId === b.id;
      const isJump = Boolean(b.island_jump);
      const col = onSelPath ? cPrimary : (isJump ? cWarn : (c.is_island ? cWarn : cChart2));
      const sw = onSelPath ? 2.6 : (isJump ? 2.2 : 1.5);
      const op = onSelPath ? 0.95 : (isJump ? 0.85 : 0.45);

      if (isJump) {
        const mx = (x1 + x2) * 0.5;
        const my = (y1 + y2) * 0.5;
        svg += '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + mx.toFixed(1) + '" y2="' + my.toFixed(1) + '" stroke="' + col + '" stroke-width="' + sw + '" stroke-dasharray="5 3" opacity="' + op + '" marker-end="url(#sp-geo-jump-arrow)" />';
        svg += '<line x1="' + mx.toFixed(1) + '" y1="' + my.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" stroke="' + col + '" stroke-width="' + sw + '" stroke-dasharray="5 3" opacity="' + op + '" />';
      } else {
        svg += '<line x1="' + x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) + '" y2="' + y2.toFixed(1) + '" stroke="' + col + '" stroke-width="' + sw + '" opacity="' + op + '" />';
      }
    });

    // Proto-Root homeland star marker at (0,0) (its label participates in relaxGeoLabels below)
    const rootIdLabel = fam.tree.root_id || 'N00';
    svg += '<text x="' + ox.toFixed(1) + '" y="' + (oy + 5).toFixed(1) + '" text-anchor="middle" font-size="14" fill="' + cPrimary + '" style="' + haloStyle + '" class="pointer-events-none">★</text>';

    // Directional purple borrowing arrows up to tNow (recent bright, earlier subtly faded)
    const activeById = {};
    activeLineages.forEach(a => { activeById[a.id] = a; });
    (fam.loans || []).forEach(ln => {
      if (ln.time_ky > tNow + 0.05) return;
      const recent = Math.abs(ln.time_ky - tNow) <= 0.35;
      const rec = activeById[ln.recipient_node_id] || (nodeById[ln.recipient_node_id] && nodeById[ln.recipient_node_id].geo);
      const don = ln.donor_node_id ? (activeById[ln.donor_node_id] || (nodeById[ln.donor_node_id] && nodeById[ln.donor_node_id].geo)) : null;
      if (!rec || !don) return;
      const x1 = sx(don.x), y1 = sy(don.y);
      const x2 = sx(rec.x), y2 = sy(rec.y);
      const dx = x2 - x1, dy = y2 - y1;
      const dist = Math.hypot(dx, dy);
      if (dist < 4) return;
      // Shorten endpoint slightly to stop at dot perimeter & curve subtly
      const trim = Math.min(9, dist * 0.25);
      const tx = x2 - (dx / dist) * trim;
      const ty = y2 - (dy / dist) * trim;
      const nx = -dy / dist, ny = dx / dist;
      const curve = Math.min(26, dist * 0.18);
      const cx = (x1 + tx) * 0.5 + nx * curve;
      const cy = (y1 + ty) * 0.5 + ny * curve;
      svg += '<path d="M ' + x1.toFixed(1) + ' ' + y1.toFixed(1) + ' Q ' + cx.toFixed(1) + ' ' + cy.toFixed(1) + ' ' + tx.toFixed(1) + ' ' + ty.toFixed(1) + '" ' +
        'fill="none" stroke="' + cLoan + '" stroke-width="' + (recent ? '2.2' : '1.4') + '" stroke-dasharray="4 3" opacity="' + (recent ? '0.95' : '0.32') + '" marker-end="url(#sp-geo-loan-arrow)">' +
        '<title>' + esc('Borrowing: ' + ln.donor_node_id + ' → ' + ln.recipient_node_id + ' @ ' + fmtNum(ln.time_ky, 2) + ' ky (' + (ln.concepts || []).join(', ') + ')') + '</title></path>';
    });

    // Active lineage isolation halos & markers
    const labelInputs = [];
    activeLineages.forEach(a => {
      const px = sx(a.x);
      const py = sy(a.y);
      const selected = state.selectedNodeId === a.id || (a.branchId && state.selectedBranchId === a.branchId);
      const dotR = selected ? 7.4 : (a.isIsland ? 6.0 : 5.5);
      const col = selected ? cPrimary : (a.isIsland ? cWarn : cChart2);

      // Concentric isolation halo ring when isolation >= 0.45
      if (Number(a.isolation || 0) >= 0.45) {
        const haloR = dotR + 3 + Math.min(1, Number(a.isolation)) * 7;
        svg += '<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="' + haloR.toFixed(1) + '" fill="' + col + '" fill-opacity="0.14" stroke="' + col + '" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="2 2" class="pointer-events-none" />';
      }

      const isoDesc = fmtNum(a.isolation, 2) + ' (' + isolationLevel(a.isolation) + (a.isolation >= 0.65 ? ', low contact' : '') + ')';
      const tipText = a.id + ' | Isolation: ' + isoDesc + (a.jump ? ' | Island jump' : (a.isIsland ? ' | Island clade' : ' | Mainland'));

      svg += '<g class="sp-geo-grp">';
      if (a.isIsland) {
        // Distinct rotated diamond for island clade lineages (colorblind-safe encoding!)
        const d = dotR + 1.4;
        const pts = px.toFixed(1) + ',' + (py - d).toFixed(1) + ' ' +
          (px + d).toFixed(1) + ',' + py.toFixed(1) + ' ' +
          px.toFixed(1) + ',' + (py + d).toFixed(1) + ' ' +
          (px - d).toFixed(1) + ',' + py.toFixed(1);
        svg += '<polygon points="' + pts + '" fill="' + col + '" stroke="' + cFg + '" stroke-width="' + (selected ? '2' : '1.2') + '" class="sp-geo-vis pointer-events-none" />';
      } else {
        svg += '<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="' + dotR + '" fill="' + col + '" stroke="' + cFg + '" stroke-width="' + (selected ? '2' : '1.1') + '" class="sp-geo-vis pointer-events-none" />';
      }
      svg += '<circle data-geo-node="' + esc(a.id) + '" data-geo-branch="' + esc(a.branchId || '') + '" cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="15" fill="transparent" class="cursor-pointer">' +
        '<title>' + esc('Click to inspect ' + tipText) + '</title></circle>';
      svg += '</g>';

      labelInputs.push({ ax: px, ay: py, dotR, label: a.id, selected });
    });

    // Include homeland label in 2D collision relaxation when visible so lineage labels never overlap it
    if (tNow > 1e-6 && ox >= pad - 12 && ox <= pad + plotW + 12 && oy >= pad - 12 && oy <= pad + plotH + 12) {
      labelInputs.push({ ax: ox, ay: oy, dotR: 8, label: rootIdLabel + ' homeland', selected: false, isHomeland: true });
    }

    // Deterministic 2D label collision repulsion + leader lines + text halos
    const placedLabels = relaxGeoLabels(labelInputs, {
      minX: pad + 6,
      maxX: pad + plotW - 6,
      minY: pad + 6,
      maxY: pad + plotH - 6
    });
    placedLabels.forEach(lb => {
      const dist = Math.hypot(lb.x - lb.ax, lb.y - lb.ay);
      if (dist > (lb.isHomeland ? 16 : 14)) {
        const ux = (lb.x - lb.ax) / dist;
        const uy = (lb.y - lb.ay) / dist;
        const lx1 = lb.ax + ux * (lb.dotR + 1.5);
        const ly1 = lb.ay + uy * (lb.dotR + 1.5);
        const lx2 = lb.x - ux * (Math.min(lb.w * 0.42, 10));
        const ly2 = lb.y - uy * 6;
        svg += '<line x1="' + lx1.toFixed(1) + '" y1="' + ly1.toFixed(1) + '" x2="' + lx2.toFixed(1) + '" y2="' + ly2.toFixed(1) + '" stroke="' + cMuted + '" stroke-width="1" opacity="' + (lb.isHomeland ? '0.35' : '0.45') + '" class="pointer-events-none" />';
      }
      if (lb.isHomeland) {
        svg += '<text x="' + lb.x.toFixed(1) + '" y="' + (lb.y + 3.5).toFixed(1) + '" text-anchor="middle" font-size="10.5" font-weight="600" fill="' + cMuted + '" style="' + haloStyle + '" class="pointer-events-none">' + esc(lb.label) + '</text>';
      } else {
        svg += '<text x="' + lb.x.toFixed(1) + '" y="' + (lb.y + 4).toFixed(1) + '" text-anchor="middle" font-size="12" fill="' + (lb.selected ? cPrimary : cFg) + '" font-weight="' + (lb.selected ? '700' : '500') + '" style="' + haloStyle + '" class="pointer-events-none">' + esc(lb.label) + '</text>';
      }
    });

    svg += '</g>';

    // Bottom status bar inside SVG
    const modeLabel = state.geoViewMode === 'world' ? ('Full World (R=' + Math.round(radius) + ')') : 'Fit Clade';
    const zoomLabel = Math.abs(state.geoZoom - 1.0) > 0.02 ? (' · ' + Math.round(state.geoZoom * 100) + '%') : '';
    svg += '<text x="' + cx0.toFixed(1) + '" y="' + (H - 7) + '" text-anchor="middle" font-size="11.5" fill="' + cMuted + '">t = ' + tNow.toFixed(2) + ' ky · ' + activeLineages.length + ' active lineages · ' + esc(modeLabel + zoomLabel) + '</text>';
    svg += '</svg>';
    return { svg, activeLineages };
  }

  function renderPhyloTab(fam) {
    const nodeById = {};
    (fam.tree.nodes || []).forEach(n => { nodeById[n.id] = n; });
    const branchById = {};
    (fam.tree.branches || []).forEach(b => { branchById[b.id] = b; });

    const selNode = nodeById[state.selectedNodeId] || fam.tree.nodes[0];
    const selBranch = branchById[state.selectedBranchId] ||
      (selNode && selNode.parent_id ? branchById[selNode.parent_id + '->' + selNode.id] : null);

    const cladoSvg = buildCladogramSvg(fam);
    const geoRes = buildGeoMapSvg(fam);
    const maxT = Number(fam.tree.root_depth_ky || 1);

    const classMap = {};
    (fam.phoneme_classes || []).forEach(c => { classMap[c.class_id] = c.members || []; });

    const bRules = selBranch ? ((fam.branch_rules && fam.branch_rules[selBranch.id]) || []) : [];
    const bEvents = selBranch ? (fam.events || []).filter(e => e.branch_id === selBranch.id) : [];
    const targetNodeForJump = selBranch ? selBranch.child_id : (selNode ? selNode.id : '');

    const rulesHtml = bRules.length
      ? bRules.map(r => {
          const flags = [];
          if (r.merger) flags.push('<span class="px-1.5 py-0.5 rounded text-xs border border-[var(--error)] text-[var(--error)]">Merger</span>');
          if (r.split) flags.push('<span class="px-1.5 py-0.5 rounded text-xs border border-[var(--chart-2)] text-[var(--chart-2)]">Split</span>');
          if (r.tonogenesis) flags.push('<span class="px-1.5 py-0.5 rounded text-xs border border-[var(--chart-4)] text-[var(--chart-4)]">Tonogenesis</span>');
          if (r.areal_source_branch_id) flags.push(pillHtml('Sprachbund ← ' + r.areal_source_branch_id, 'var(--chart-4)', 'Areal sound-change diffusion (Sprachbund)'));
          if (r.linkage_origin_branch_id || r.linkage_group_id) flags.push(pillHtml('Linkage ↔ ' + (r.linkage_origin_branch_id || r.linkage_group_id), 'var(--chart-6)', 'Post-split dialect-continuum linkage'));
          const ext = r.extension || null;
          if (ext) {
            const opTxt = ext.operation ? (' · ' + ext.operation.replace(/_/g, ' ')) : '';
            const hasCitScope = ext.citation_firing_count !== undefined && ext.citation_firing_count !== null;
            if (hasCitScope) {
              const citF = Number(ext.citation_firing_count || 0);
              const fullF = Number(ext.firing_count || 0);
              const citC = Number(ext.citation_concept_count || 0);
              const fullC = Number(ext.concept_count || 0);
              const isParOnly = Boolean(ext.paradigm_only || (fullF > 0 && citF === 0));
              if (isParOnly) {
                flags.push(pillHtml(
                  '0 cit / ' + String(fullF) + ' full ' + (fullF === 1 ? 'firing' : 'firings') +
                  ' (' + String(fullC) + (fullC === 1 ? ' concept' : ' concepts') + ')' + opTxt,
                  'var(--primary)',
                  'Citation-scoped vs. full-grammar firings in truth/rule_extensions.json'
                ));
                flags.push(pillHtml(
                  'paradigm-only',
                  'var(--chart-3)',
                  'Fired only on non-citation oblique paradigm forms (0 citation-form firings)'
                ));
              } else if (citF !== fullF || citC !== fullC) {
                flags.push(pillHtml(
                  String(citF) + ' cit / ' + String(fullF) + ' full firings' +
                  ' (' + String(citC) + '/' + String(fullC) + ' concepts)' + opTxt,
                  'var(--primary)',
                  'Citation-scoped (' + String(citF) + ' firings, ' + String(citC) + ' concepts) vs. full-grammar (' + String(fullF) + ' firings, ' + String(fullC) + ' concepts)'
                ));
              } else {
                flags.push(pillHtml(
                  String(citF) + (citF === 1 ? ' cit firing' : ' cit firings') +
                  ' (' + String(citC) + (citC === 1 ? ' concept' : ' concepts') + ')' + opTxt,
                  'var(--primary)',
                  'Exact citation-scoped rule firings recorded in truth/rule_extensions.json'
                ));
              }
            } else {
              flags.push(pillHtml(
                String(ext.firing_count) + (Number(ext.firing_count) === 1 ? ' firing' : ' firings') +
                ' (' + String(ext.concept_count) + (Number(ext.concept_count) === 1 ? ' concept' : ' concepts') + ')' + opTxt,
                'var(--primary)',
                'Exact rule firings recorded in truth/rule_extensions.json'
              ));
            }
          }
          const deltaStr = Object.entries(r.delta || {}).map(([k, v]) => v + k).join(', ');
          const classHints = (r.classes || []).map(cid => {
            const mem = (classMap[cid] || []).slice(0, 10).join(' ');
            return '<span class="text-xs text-[var(--muted-foreground)] font-mono break-words">$' + esc(cid) + '={' + escHtmlWithTones(mem) + '}</span>';
          }).join(' ');
          const extSamples = (ext && Array.isArray(ext.samples)) ? ext.samples : [];
          const extScopeTotal = (ext && ext.samples_scope === 'citation' && ext.citation_firing_count !== undefined && ext.citation_firing_count !== null)
            ? Number(ext.citation_firing_count)
            : Number((ext && ext.firing_count) || 0);
          const extScopeNote = (ext && ext.paradigm_only)
            ? '<span class="text-[10px] font-mono px-1 py-0.25 rounded border border-[var(--chart-3)] text-[var(--chart-3)]">paradigm-only</span>'
            : '';
          const extSamplesHtml = extSamples.length
            ? '<div class="flex flex-wrap items-center gap-1 pt-1 border-t border-[var(--card-border)]">' +
              '<span class="text-[11px] font-medium text-[var(--muted-foreground)] mr-0.5">Firings:</span>' +
              extScopeNote +
              extSamples.map(ex => (
                '<button type="button" data-jump-concept="' + esc(ex.concept_id) + '" data-jump-node="' + esc(targetNodeForJump) + '" ' +
                'title="Trace ' + esc(ex.concept_id) + ' in Tab 2 (' + esc(ex.before) + ' → ' + esc(ex.after) + ')" ' +
                'class="sp-btn px-1.5 py-0.5 rounded bg-[var(--card)] border border-[var(--card-border)] hover:bg-[var(--accent)] font-mono text-[11px] text-[var(--muted-foreground)]">' +
                esc(ex.concept_id) + ': <span class="text-[var(--foreground)] font-semibold">' + escHtmlWithTones(ex.before) + ' → ' + escHtmlWithTones(ex.after) + '</span></button>'
              )).join('') +
              (extScopeTotal > extSamples.length
                ? '<span class="text-[11px] font-mono text-[var(--muted-foreground)]">+' + esc(extScopeTotal - extSamples.length) + ' more</span>'
                : '') +
              '</div>'
            : '';
          return (
            '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)] space-y-1 min-w-0">' +
            '  <div class="flex flex-wrap items-center justify-between gap-2 min-w-0">' +
            '    <span class="font-mono text-xs font-semibold text-[var(--foreground)] break-words min-w-0">#' + esc(r.step_order) + ' · ' + escHtmlWithTones(r.dsl) + '</span>' +
            '    <span class="text-xs font-mono text-[var(--muted-foreground)]">t=' + fmtNum(r.time_ky, 2) + ' ky · ' + esc(humanRuleFamily(r.family)) + ' · ' + esc(r.affected) + ' forms</span>' +
            '  </div>' +
            (deltaStr || flags.length ? '<div class="flex flex-wrap items-center gap-1.5 text-xs">' + (deltaStr ? '<span class="font-mono text-[var(--code-foreground)]">Δ[' + esc(deltaStr) + ']</span>' : '') + flags.join(' ') + '</div>' : '') +
            (classHints ? '<div class="flex flex-wrap gap-2">' + classHints + '</div>' : '') +
            extSamplesHtml +
            '</div>'
          );
        }).join('')
      : '<p class="text-xs text-[var(--muted-foreground)]">No regular sound laws on this branch.</p>';

    const nonRuleEvents = bEvents.filter(e => e.kind !== 'sound_change');
    const branchProsodyEvents = bEvents.filter(e => e.kind === 'prosody_shift');
    const branchProsodyCalloutHtml = branchProsodyEvents.length
      ? '<div class="p-2.5 rounded border border-[var(--chart-6)] bg-[var(--content)] space-y-1.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2">' +
        '    <span class="text-xs font-semibold text-[var(--chart-6)]">Prosody &amp; Syllable-Template Shifts on Branch (' + esc(branchProsodyEvents.length) + ')</span>' +
        '  </div>' +
        branchProsodyEvents.map(pe => {
          const pDet = pe.details || {};
          const reasonPill = renderProsodyReasonPill(pDet.reason);
          const affCnt = Number(pe.num_concepts || 0);
          return (
            '<div class="flex flex-wrap items-center justify-between gap-2 text-xs">' +
            '  <div class="flex flex-wrap items-center gap-1.5">' +
            reasonPill +
            '    <span class="font-mono text-[var(--foreground)]">' + escHtmlWithTones(pe.summary || 'Prosodic / syllable reanalysis') + '</span>' +
            '  </div>' +
            '  <span class="font-mono text-[11px] text-[var(--muted-foreground)]">t=' + fmtNum(pe.time_ky, 2) + ' ky' + (affCnt > 0 ? (' · ' + esc(affCnt) + ' concepts') : '') + '</span>' +
            '</div>'
          );
        }).join('') +
        '</div>'
      : '';
    const branchTailEvents = (selBranch && Array.isArray(selBranch.tail_events)) ? selBranch.tail_events : [];
    const branchTailCalloutHtml = branchTailEvents.length
      ? '<div class="p-2.5 rounded border border-[var(--warning)] bg-[var(--content)] space-y-1.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2">' +
        '    <span class="text-xs font-semibold text-[var(--warning)]">WALS Rare Typological Tail Events on Branch (' + esc(branchTailEvents.length) + ')</span>' +
        '  </div>' +
        branchTailEvents.map(te => {
          const multPill = (te.multiplier !== null && te.multiplier !== undefined)
            ? pillHtml('×' + fmtNum(te.multiplier, 2), 'var(--chart-3)', 'WALS rare-tail acceptance multiplier')
            : '';
          const rulePill = te.rule_id
            ? pillHtml(
                String(te.rule_id) + (Number(te.rule_count || 0) > 1 ? (' (' + String(te.rule_count) + ' rules)') : ''),
                'var(--border)',
                'Triggering sound-change rule ID'
              )
            : '';
          const invDelta = (te.pre_count !== undefined && te.pre_count !== null && te.post_count !== undefined && te.post_count !== null)
            ? '<span class="font-mono text-[11px] text-[var(--muted-foreground)]">inv ' + esc(te.pre_count) + '→' + esc(te.post_count) + '</span>'
            : '';
          return (
            '<div class="flex flex-wrap items-center justify-between gap-2 text-xs">' +
            '  <div class="flex flex-wrap items-center gap-1.5">' +
            renderTailTagBadge(te.tag) + multPill + rulePill +
            '  </div>' +
            invDelta +
            '</div>'
          );
        }).join('') +
        '</div>'
      : '';
    const eventsHtml = nonRuleEvents.length
      ? nonRuleEvents.map(e => {
          const cBtns = (e.concepts || []).slice(0, 5).map(cid => (
            '<button type="button" data-jump-concept="' + esc(cid) + '" data-jump-node="' + esc(targetNodeForJump) + '" ' +
            'title="Open ' + esc(cid) + ' in Tab 2 Derivation Trace" ' +
            'class="sp-btn px-2 py-0.5 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] hover:text-[var(--primary)] font-mono text-[11px] font-semibold">' + esc(cid) + ' <span aria-hidden="true">→</span></button>'
          )).join(' ');
          const extraCnt = Number(e.num_concepts) > 5 ? '<span class="text-[11px] font-mono text-[var(--muted-foreground)]">+' + esc(Number(e.num_concepts) - 5) + '</span>' : '';
          const det = e.details || {};
          const evOp = String(e.operation || det.operation || det.kind || '').toLowerCase();
          const evPills = collectV03ProvenancePills(det).concat(collectV04MorphPills(Object.assign({}, det, e.cell_pressure_multiplier !== undefined ? { cell_pressure_multiplier: e.cell_pressure_multiplier } : {}), ''));
          if (det.grammaticalized && (det.grammaticalized_source_form || det.grammaticalized_from_etymon_id)) {
            const gSrc = det.grammaticalized_source_form ? ('*' + det.grammaticalized_source_form) : det.grammaticalized_from_etymon_id;
            evPills.push(pillHtml('grammaticalized < ' + gSrc, 'var(--chart-3)', 'Grammaticalized from lexical root'));
          }
          if (Number(det.class_migrations_count || 0) > 0) {
            evPills.push(pillHtml('class migrations: ' + det.class_migrations_count, 'var(--chart-3)', 'Inter-class migration to productive paradigm'));
          }
          if (Number(det.contagion_boosted_count || 0) > 0) {
            evPills.push(pillHtml('class contagion (' + det.contagion_boosted_count + ')', 'var(--chart-5)', 'Class-contagion analogical leveling'));
          }
          if (det.mechanism === 'core_colex_shift' && det.source_core_concept_id) {
            evPills.push(pillHtml('colexified/derived ← ' + det.source_core_concept_id, 'var(--warning)', 'Core-to-core colexification/derivation shift'));
          }
          let evKindHtml;
          if (e.kind === 'prosody_shift') {
            const psReasonPill = renderProsodyReasonPill(det.reason);
            evKindHtml = '<span class="px-1.5 py-0.5 rounded font-semibold border ' + badgeColorClass('PROSODY_SHIFT') + '">' + esc(humanTag('PROSODY_SHIFT')) + '</span>' +
              (psReasonPill ? ' ' + psReasonPill : '') +
              (e.summary ? ' <span class="text-[var(--muted-foreground)]">' + escHtmlWithTones(e.summary) + '</span>' : '');
          } else if (e.kind === 'morphology' && (evOp === 'paradigm_feature_gain' || evOp === 'paradigm_feature_loss' || evOp === 'paradigm_class_split')) {
            const mTag = evOp === 'paradigm_feature_gain' ? 'CELL_GAIN' : (evOp === 'paradigm_feature_loss' ? 'CELL_LOSS' : 'CLASS_SPLIT');
            evKindHtml = '<span class="px-1.5 py-0.5 rounded font-semibold border ' + badgeColorClass(mTag) + '">' + esc(humanTag(mTag)) + '</span>' +
              (e.summary ? ' <span class="text-[var(--muted-foreground)]">' + escHtmlWithTones(e.summary) + '</span>' : '');
          } else {
            evKindHtml = '<span class="font-medium text-[var(--foreground)]">' + esc(humanEventKind(e.kind)) +
              (e.donor_node_id ? ' <span class="font-mono text-[var(--muted-foreground)]">(from ' + esc(e.donor_node_id) + ')</span>' : '') + '</span>';
          }
          return (
            '<div class="flex flex-wrap items-center justify-between gap-2 py-1.5 border-b border-[var(--card-border)] last:border-0 text-xs">' +
            '  <div class="flex flex-wrap items-center gap-1.5">' + evKindHtml + (evPills.length ? ' ' + evPills.join(' ') : '') + '</div>' +
            '  <div class="flex flex-wrap items-center gap-1.5"><span class="font-mono text-[var(--muted-foreground)]">t=' + fmtNum(e.time_ky, 2) + ' ky</span>' + cBtns + extraCnt + '</div>' +
            '</div>'
          );
        }).join('')
      : '<p class="text-xs text-[var(--muted-foreground)]">No non-phonological events on this branch.</p>';

    const invHtml = (selNode && selNode.inventory && selNode.inventory.length)
      ? selNode.inventory.map(p => '<span class="inline-block px-1.5 py-0.5 rounded text-xs font-mono border border-[var(--border)] bg-[var(--content)] text-[var(--foreground)]">' + escHtmlWithTones(p) + '</span>').join(' ')
      : '<span class="text-xs text-[var(--muted-foreground)]">Inventory not recorded.</span>';

    const selAttestedTones = (selNode && Array.isArray(selNode.attested_tone_categories)) ? selNode.attested_tone_categories : [];
    const tonesEntries = (selNode && selNode.tones) ? Object.entries(selNode.tones) : [];
    const hasNodeTones = selAttestedTones.length > 0 || tonesEntries.length > 0;
    const tonesHtml = selAttestedTones.length
      ? renderAttestedToneChips(selNode, 0)
      : (tonesEntries.length
          ? tonesEntries.map(([k, v]) => '<span class="inline-block px-2 py-0.5 rounded text-xs font-mono border border-[var(--chart-4)] text-[var(--chart-4)]">' + escHtmlWithTones(k + ' → ' + v) + '</span>').join(' ')
          : '<span class="text-xs text-[var(--muted-foreground)]">Non-tonal (atonal)</span>');

    const rawToneMetaEntries = (selNode && selNode.tone_meta) ? Object.entries(selNode.tone_meta) : [];
    const toneMetaEntries = rawToneMetaEntries.filter(([, mv]) => {
      const low = String(mv || '').trim().toLowerCase();
      return low !== '' && low !== 'atonal' && low !== 'none';
    });
    const toneMetaHtml = toneMetaEntries.length
      ? '<div class="flex flex-wrap gap-1.5 pt-1">' + toneMetaEntries.map(([mk, mv]) =>
          '<span title="' + esc(mk + '=' + mv) + '" class="px-2 py-0.5 rounded text-xs border border-[var(--border)] bg-[var(--content)] text-[var(--muted-foreground)]">' + esc(humanToneMetaLabel(mk, mv)) + '</span>'
        ).join('') + '</div>'
      : '';

    const geoSummary = (selNode && selNode.geo)
      ? 'Coordinates (' + fmtNum(selNode.geo.x, 2) + ', ' + fmtNum(selNode.geo.y, 2) + ') · Isolation: ' + fmtNum(selNode.geo.isolation, 2) + ' (' + isolationLevel(selNode.geo.isolation) + ') · Sound-change rate (rₑ): ' + fmtNum(selNode.geo.rate_mult, 2) + (selNode.geo.island_jump ? ' · Island jump' : (selNode.is_island ? ' · Island clade' : ''))
      : 'No geography data';

    const nodeMetaPills = [];
    if (selNode && selNode.blind_id) {
      nodeMetaPills.push(pillHtml('Blind ' + selNode.blind_id + ' → True ' + selNode.id, 'var(--primary)', 'Shuffled blind solver taxon ID mapped to ground-truth leaf'));
    }
    if (selNode && selNode.geo && selNode.geo.prestige_score !== null && selNode.geo.prestige_score !== undefined) {
      nodeMetaPills.push(pillHtml('Prestige: ' + formatSignedPrestige(selNode.geo.prestige_score), 'var(--chart-3)', 'Asymmetric sociolinguistic prestige score'));
    }
    if (selNode && selNode.syllable_grammar) {
      nodeMetaPills.push(renderSyllableGrammarBadge(selNode.syllable_grammar));
    }
    if (selNode && selNode.stress_system) {
      nodeMetaPills.push(renderStressSystemBadge(selNode.stress_system));
    }
    if (selNode && selNode.is_leaf && selNode.stress_transcribed !== undefined) {
      nodeMetaPills.push(renderLeafStressTranscribedBadge(selNode.stress_transcribed));
    }
    if (selNode && Array.isArray(selNode.marginal_inventory) && selNode.marginal_inventory.length) {
      nodeMetaPills.push(pillHtml('Marginal: ' + selNode.marginal_inventory.map(s => '/' + s + '/').join(', '), 'var(--chart-4)', 'Prestige-gated marginal loan phonemes'));
    }
    if (selNode && Array.isArray(selNode.tail_tags) && selNode.tail_tags.length) {
      selNode.tail_tags.forEach(tag => nodeMetaPills.push(renderTailTagBadge(tag)));
    }
    const nodeMetaPillsHtml = nodeMetaPills.length
      ? '<div class="flex flex-wrap gap-1.5">' + nodeMetaPills.join('') + '</div>'
      : '';

    const cladoSpan = state.mapExpanded ? 'lg:col-span-12' : 'lg:col-span-6';
    const mapSpan = state.mapExpanded ? 'lg:col-span-12' : 'lg:col-span-6';
    const cladoVisCls = state.mobilePhyloView === 'map' ? 'hidden lg:flex' : 'flex';
    const mapVisCls = state.mobilePhyloView === 'tree' ? 'hidden lg:flex' : 'flex';

    const fitCls = state.geoViewMode === 'fit'
      ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]'
      : 'bg-[var(--content)] text-[var(--muted-foreground)] border-[var(--border)] hover:bg-[var(--accent)]';
    const worldCls = state.geoViewMode === 'world'
      ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]'
      : 'bg-[var(--content)] text-[var(--muted-foreground)] border-[var(--border)] hover:bg-[var(--accent)]';

    const treeScrollCls = !state.mobileTreeFit
      ? 'bg-[var(--primary)] text-[var(--primary-foreground)]'
      : 'bg-[var(--content)] text-[var(--muted-foreground)] hover:bg-[var(--accent)]';
    const treeFitCls = state.mobileTreeFit
      ? 'bg-[var(--primary)] text-[var(--primary-foreground)]'
      : 'bg-[var(--content)] text-[var(--muted-foreground)] hover:bg-[var(--accent)]';

    const cladoCardHtml =
      '    <div class="' + cladoSpan + ' ' + cladoVisCls + ' bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0 flex-col justify-between">' +
      '      <div class="min-w-0">' +
      '        <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '          <div class="flex flex-wrap items-center gap-2">' +
      '            <h2 class="text-sm font-semibold text-[var(--foreground)]">Time-Calibrated Cladogram</h2>' +
      '            <span class="sp-hint-pill">Click any node or branch ↓</span>' +
      '          </div>' +
      '          <div class="flex flex-wrap items-center gap-2">' +
      '            <div class="sm:hidden inline-flex rounded overflow-hidden border border-[var(--border)]" role="group" aria-label="Cladogram mobile width">' +
      '              <button id="sp-clado-scroll-btn" type="button" aria-pressed="' + (!state.mobileTreeFit ? 'true' : 'false') + '" class="px-2 py-1 text-xs font-semibold ' + treeScrollCls + '">Scroll 1:1</button>' +
      '              <button id="sp-clado-fit-btn" type="button" aria-pressed="' + (state.mobileTreeFit ? 'true' : 'false') + '" class="px-2 py-1 text-xs font-semibold ' + treeFitCls + '">Fit Width</button>' +
      '            </div>' +
      '            <label class="sp-btn inline-flex items-center gap-1.5 px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--foreground)] cursor-pointer">' +
      '              <input id="sp-toggle-loans" type="checkbox" class="accent-[var(--primary)]"' + (state.showLoanArcs ? ' checked' : '') + ' />' +
      '              <span>Borrowing arcs (' + esc((fam.loans || []).length) + ')</span>' +
      '            </label>' +
      '          </div>' +
      '        </div>' +
      '        <div id="sp-clado-wrap" role="region" tabindex="0" aria-label="Time-calibrated cladogram" class="overflow-x-auto pt-2" style="-webkit-overflow-scrolling:touch;">' + cladoSvg + '</div>' +
      '      </div>' +
      '      <div class="pt-2 mt-2 border-t border-[var(--card-border)] flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--muted-foreground)]">' +
      '        <span class="inline-flex items-center gap-1"><span class="inline-block w-3 h-0.5" style="background:var(--chart-1)"></span>Mainland branch</span>' +
      '        <span class="inline-flex items-center gap-1"><span class="inline-block w-3 h-0.5" style="background:var(--warning)"></span>Island dispersal</span>' +
      '        <span>Thickness = Sound-change rate (rₑ)</span>' +
      '        <span class="inline-flex items-center gap-1"><span style="color:var(--chart-4)">┄▸</span>Borrowing (donor → recipient)</span>' +
      '        <span>♪ Tonal</span>' +
      ((fam.tree.nodes || []).some(n => n.is_leaf && n.stress_transcribed === true) ? '        <span><span style="color:var(--chart-5);font-weight:700">ˈ</span> Stress transcribed</span>' : '') +
      ((fam.tree.branches || []).some(b => Number(b.prosody_shift_count || 0) > 0) ? '        <span><span style="color:var(--chart-6)">◆</span> Prosody shift</span>' : '') +
      '        <span>N rules = Sound laws</span>' +
      '      </div>' +
      '    </div>';

    const geoDomainR = Math.round(Number((fam.geography_domain && fam.geography_domain.radius) || 10));
    const worldBtnLabel = geoDomainR === 10 ? 'Full World (R=10)' : ('Full World (R=' + geoDomainR + ')');

    const mapCardHtml =
      '    <div class="' + mapSpan + ' ' + mapVisCls + ' bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0 flex-col justify-between">' +
      '      <div class="min-w-0">' +
      '        <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '          <div class="min-w-0 space-y-0.5">' +
      '            <div class="flex flex-wrap items-center gap-2">' +
      '              <h2 class="text-sm font-semibold text-[var(--foreground)]">Spatial Dispersal &amp; Geographic Isolation</h2>' +
      '              <span class="sp-hint-pill">Click dots · Drag to pan</span>' +
      '            </div>' +
      '            <p class="text-xs text-[var(--muted-foreground)]">2D migration from Proto-Root (★); dashed amber arcs mark island jumps.</p>' +
      '          </div>' +
      '          <div class="flex flex-wrap items-center gap-1.5 min-w-0 max-w-full">' +
      '            <div class="inline-flex rounded-md overflow-hidden border border-[var(--border)]">' +
      '              <button id="sp-geo-mode-fit" type="button" aria-pressed="' + (state.geoViewMode === 'fit' ? 'true' : 'false') + '" class="px-2.5 py-1 text-xs font-semibold ' + fitCls + '">Fit Clade</button>' +
      '              <button id="sp-geo-mode-world" type="button" aria-pressed="' + (state.geoViewMode === 'world' ? 'true' : 'false') + '" class="px-2.5 py-1 text-xs font-semibold ' + worldCls + '">' + esc(worldBtnLabel) + '</button>' +
      '            </div>' +
      '            <div class="inline-flex items-center gap-1">' +
      '              <button id="sp-geo-zoom-in" type="button" aria-label="Zoom in map" title="Zoom in" class="sp-btn px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-mono font-bold text-[var(--foreground)]">+</button>' +
      '              <button id="sp-geo-zoom-out" type="button" aria-label="Zoom out map" title="Zoom out" class="sp-btn px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-mono font-bold text-[var(--foreground)]">−</button>' +
      '              <button id="sp-geo-zoom-reset" type="button" title="Reset zoom and pan" class="sp-btn px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-semibold text-[var(--foreground)]">Reset</button>' +
      '            </div>' +
      '            <button id="sp-map-expand-btn" type="button" class="sp-btn hidden lg:inline-flex px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-semibold text-[var(--foreground)]">' + (state.mapExpanded ? 'Split' : 'Expand Map') + '</button>' +
      '            <button id="sp-play-btn" type="button" class="sp-btn px-3 py-1 rounded border border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)] text-xs font-semibold">' + (state.playing ? '⏸ Pause' : '▶ Play') + '</button>' +
      '          </div>' +
      '        </div>' +
      '        <div id="sp-geo-wrap" class="pt-2" style="touch-action:none;">' + geoRes.svg + '</div>' +
      '      </div>' +
      '      <div class="pt-2 border-t border-[var(--card-border)] space-y-2">' +
      '        <div class="space-y-1">' +
      '          <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)]">' +
      '            <span>Time Scrubber (pinch/scroll to zoom · drag to pan)</span>' +
      '            <span id="sp-time-readout" class="font-mono tabular-nums text-[var(--foreground)]">t = ' + state.timeKy.toFixed(2) + ' / ' + maxT.toFixed(2) + ' ky</span>' +
      '          </div>' +
      '          <input id="sp-time-slider" type="range" aria-label="Phylogenetic time depth scrubber" min="0" max="' + maxT.toFixed(3) + '" step="' + Math.max(0.02, maxT / 100).toFixed(3) + '" value="' + state.timeKy.toFixed(3) + '" class="w-full accent-[var(--primary)]" />' +
      '        </div>' +
      '        <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--muted-foreground)]">' +
      '          <span><span style="color:var(--primary)">★</span> Proto-Root homeland</span>' +
      '          <span><span style="color:var(--chart-2)">●</span> Mainland lineage</span>' +
      '          <span><span style="color:var(--warning)">◆</span> Island lineage</span>' +
      '          <span>◌ Halo = Isolation score</span>' +
      '          <span><span style="color:var(--warning)">┄▸</span> Island jump</span>' +
      '          <span><span style="color:var(--chart-4)">┄▸</span> Borrowing</span>' +
      '        </div>' +
      '      </div>' +
      '    </div>';

    const topGridHtml = state.mapExpanded ? (mapCardHtml + cladoCardHtml) : (cladoCardHtml + mapCardHtml);

    const mobilePhyloSwitcher =
      '<div class="lg:hidden flex items-center gap-1 p-1 rounded-lg bg-[var(--card)] border border-[var(--border)]" role="group" aria-label="Phylogeny mobile view">' +
      [
        { id: 'both', label: 'Stacked' },
        { id: 'tree', label: 'Cladogram' },
        { id: 'map', label: '2D Map' }
      ].map(v => {
        const act = state.mobilePhyloView === v.id;
        const cls = act
          ? 'bg-[var(--primary)] text-[var(--primary-foreground)]'
          : 'text-[var(--muted-foreground)] hover:text-[var(--foreground)]';
        return '<button type="button" data-phylo-view="' + v.id + '" aria-pressed="' + (act ? 'true' : 'false') + '" class="flex-1 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ' + cls + '">' + v.label + '</button>';
      }).join('') +
      '</div>';

    const selInvCount = (selNode && selNode.inventory) ? selNode.inventory.length : 0;
    const jumpBarHtml = selNode
      ? '<div id="sp-phylo-jump-bar" class="lg:hidden sticky bottom-2 z-10 flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg border border-[var(--primary)] bg-[var(--card)] shadow-sm text-xs">' +
        '  <span class="font-medium text-[var(--foreground)] min-w-0">Selected: <span class="font-mono font-semibold text-[var(--primary)]">' + esc(selNode.id) + '</span> · ' + esc(selInvCount) + ' phonemes</span>' +
        '  <button type="button" id="sp-jump-inspector-btn" class="shrink-0 px-2.5 py-1.5 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">Jump to Phonology &amp; Rules <span aria-hidden="true">↓</span></button>' +
        '</div>'
      : '';

    const branchMorphPills = [];
    if (selBranch) {
      if (Number(selBranch.paradigm_cells_gained || 0) > 0) {
        branchMorphPills.push(pillHtml('+' + selBranch.paradigm_cells_gained + (Number(selBranch.paradigm_cells_gained) === 1 ? ' cell' : ' cells'), 'var(--success)', 'Paradigm cells gained on this branch'));
      }
      if (Number(selBranch.paradigm_cells_lost || 0) > 0) {
        branchMorphPills.push(pillHtml('−' + selBranch.paradigm_cells_lost + (Number(selBranch.paradigm_cells_lost) === 1 ? ' cell' : ' cells'), 'var(--warning)', 'Paradigm cells lost on this branch'));
      }
      if (Number(selBranch.paradigm_class_splits || 0) > 0) {
        branchMorphPills.push(pillHtml(selBranch.paradigm_class_splits + (Number(selBranch.paradigm_class_splits) === 1 ? ' class split' : ' class splits'), 'var(--chart-5)', 'Inflectional class splits on this branch'));
      }
      if (Number(selBranch.prosody_shift_count || 0) > 0) {
        branchMorphPills.push(pillHtml(selBranch.prosody_shift_count + (Number(selBranch.prosody_shift_count) === 1 ? ' prosody shift' : ' prosody shifts'), 'var(--chart-6)', 'Stress shift or syllable-template drift on this branch'));
      }
      if (branchTailEvents.length) {
        branchMorphPills.push(pillHtml(branchTailEvents.length + (branchTailEvents.length === 1 ? ' WALS tail' : ' WALS tails'), 'var(--warning)', 'Rare WALS typological tail event(s) logged on this branch'));
      }
      const pNodeB = nodeById[selBranch.parent_id];
      const cNodeB = nodeById[selBranch.child_id];
      const pReg = (pNodeB && pNodeB.tone_regime) || '';
      const cReg = (cNodeB && cNodeB.tone_regime) || '';
      const pCatN = pNodeB ? ((Array.isArray(pNodeB.attested_tone_categories) && pNodeB.attested_tone_categories.length) || Object.keys(pNodeB.tones || {}).length) : 0;
      const cCatN = cNodeB ? ((Array.isArray(cNodeB.attested_tone_categories) && cNodeB.attested_tone_categories.length) || Object.keys(cNodeB.tones || {}).length) : 0;
      if (pReg || cReg || pCatN > 0 || cCatN > 0) {
        if (pReg && cReg && pReg !== cReg) {
          branchMorphPills.push(pillHtml(
            'Tone: ' + humanToneMetaLabel('tone_regime', pReg) + ' → ' + humanToneMetaLabel('tone_regime', cReg) + ' (' + pCatN + '→' + cCatN + ' cats)',
            'var(--chart-4)',
            'Tonal regime transition across branch'
          ));
        } else if (pCatN !== cCatN) {
          branchMorphPills.push(pillHtml(
            'Tones: ' + String(pCatN) + ' → ' + String(cCatN) + ' cats',
            'var(--chart-4)',
            'Attested tone category count change across branch'
          ));
        } else if (cReg) {
          branchMorphPills.push(pillHtml(
            'Tone: ' + humanToneMetaLabel('tone_regime', cReg) + (cCatN > 0 ? (' (' + String(cCatN) + ' cats)') : ''),
            'var(--chart-4)',
            'Active tonal regime on branch'
          ));
        }
      }
    }

    const allTreeNodes = fam.tree.nodes || [];
    const hasAnyLeafStressFlag = allTreeNodes.some(n => n.is_leaf && n.stress_transcribed !== undefined);
    const hasAnyTonalNode = allTreeNodes.some(n =>
      Boolean(n.tone_regime) ||
      (Array.isArray(n.attested_tone_categories) && n.attested_tone_categories.length > 0) ||
      (n.tones && Object.keys(n.tones).length > 0)
    );
    const hasAnyTailTags = allTreeNodes.some(n => Array.isArray(n.tail_tags) && n.tail_tags.length > 0);
    const hasAnyProsodyMeta = allTreeNodes.some(n =>
      n.stress_system || n.syllable_grammar || n.stress_transcribed !== undefined
    ) || hasAnyTonalNode || hasAnyTailTags;
    const prosodyMatrixHtml = hasAnyProsodyMeta
      ? '<details class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0"' + (hasAnyLeafStressFlag || hasAnyTonalNode || hasAnyTailTags || Number((fam.summary && fam.summary.prosody_shift_count) || 0) > 0 ? ' open' : '') + '>' +
        '  <summary class="cursor-pointer flex flex-wrap items-center justify-between gap-2 text-sm font-semibold text-[var(--foreground)] select-none">' +
        '    <span>Node &amp; Leaf Prosody / Syllable Grammar Overview (' + esc(allTreeNodes.length) + ' lineages)</span>' +
        '    <span class="sp-hint-pill">Click any lineage row to inspect ↑</span>' +
        '  </summary>' +
        '  <div class="sp-table-scroll mt-2" role="region" tabindex="0" aria-label="Node and leaf prosody and syllable grammar table">' +
        '    <table class="sp-sticky-table sp-has-sticky-col w-full text-left">' +
        '      <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '        <th class="py-1.5 px-2 whitespace-nowrap">Lineage</th>' +
        '        <th class="py-1.5 px-2 whitespace-nowrap">Role</th>' +
        '        <th class="py-1.5 px-2 whitespace-nowrap">Stress System</th>' +
        '        <th class="py-1.5 px-2 whitespace-nowrap">Syllable Grammar (O,C)</th>' +
        (hasAnyLeafStressFlag ? '<th class="py-1.5 px-2 whitespace-nowrap">Leaf Stress Marking</th>' : '') +
        (hasAnyTonalNode ? '<th class="py-1.5 px-2 whitespace-nowrap">Tone Regime &amp; Categories</th>' : '') +
        (hasAnyTailTags ? '<th class="py-1.5 px-2 whitespace-nowrap">WALS Rare Tails</th>' : '') +
        '        <th class="py-1.5 px-2 whitespace-nowrap">Incoming Branch Prosody Shifts</th>' +
        '      </tr></thead>' +
        '      <tbody>' +
        allTreeNodes.map(n => {
          const isSel = selNode && selNode.id === n.id;
          const inBid = n.parent_id ? (n.parent_id + '->' + n.id) : null;
          const inB = inBid ? branchById[inBid] : null;
          const bPs = (inB && Array.isArray(inB.prosody_shifts)) ? inB.prosody_shifts : [];
          const indentPx = (Number(n.depth) || 0) * 12;
          const roleLbl = n.is_root ? 'Proto-Root' : (n.is_leaf ? 'Daughter' : 'Proto-Node');
          const blindTag = n.blind_id ? (' <span class="text-[11px] text-[var(--muted-foreground)]">(Blind ' + esc(n.blind_id) + ')</span>') : '';
          const psCellHtml = bPs.length
            ? '<div class="flex flex-wrap items-center gap-1">' + bPs.map(ps => (
                renderProsodyReasonPill(ps.reason) + ' <span class="font-mono text-[11px] text-[var(--foreground)]">' + escHtmlWithTones(ps.summary) + '</span>'
              )).join(' ') + '</div>'
            : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';
          const toneRegimeHtml = renderToneRegimePills(n);
          const toneChipsHtml = renderAttestedToneChips(n, 8);
          const toneCellHtml = (toneRegimeHtml || toneChipsHtml)
            ? '<div class="flex flex-wrap items-center gap-1">' + toneRegimeHtml + (toneRegimeHtml && toneChipsHtml ? ' ' : '') + toneChipsHtml + '</div>'
            : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';
          const tailCellHtml = (Array.isArray(n.tail_tags) && n.tail_tags.length)
            ? '<div class="flex flex-wrap items-center gap-1">' + n.tail_tags.map(renderTailTagBadge).join(' ') + '</div>'
            : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';
          return (
            '<tr data-select-lineage="' + esc(n.id) + '" tabindex="0" role="button" aria-label="Select lineage ' + esc(n.id) + '" class="sp-row-hoverable cursor-pointer ' + (isSel ? 'sp-row-active' : '') + '">' +
            '  <td class="py-1.5 px-2 text-xs font-mono whitespace-nowrap" style="padding-left:' + (8 + indentPx) + 'px">' +
            '    <span class="' + (n.is_leaf ? 'font-semibold text-[var(--foreground)]' : 'text-[var(--muted-foreground)]') + '">' + (n.is_leaf ? '└ ' : '▸ ') + esc(n.id) + '</span>' + blindTag +
            '  </td>' +
            '  <td class="py-1.5 px-2 text-xs text-[var(--muted-foreground)] whitespace-nowrap">' + esc(roleLbl) + '</td>' +
            '  <td class="py-1.5 px-2 whitespace-nowrap">' + (n.stress_system ? renderStressSystemBadge(n.stress_system) : '<span class="text-xs text-[var(--muted-foreground)]">—</span>') + '</td>' +
            '  <td class="py-1.5 px-2 whitespace-nowrap">' + (n.syllable_grammar ? renderSyllableGrammarBadge(n.syllable_grammar) : '<span class="text-xs text-[var(--muted-foreground)]">—</span>') + '</td>' +
            (hasAnyLeafStressFlag
              ? '  <td class="py-1.5 px-2 whitespace-nowrap">' + (n.is_leaf ? (renderLeafStressTranscribedBadge(n.stress_transcribed) || '<span class="text-xs text-[var(--muted-foreground)]">—</span>') : '<span class="text-xs text-[var(--muted-foreground)]">—</span>') + '</td>'
              : '') +
            (hasAnyTonalNode ? '  <td class="py-1.5 px-2">' + toneCellHtml + '</td>' : '') +
            (hasAnyTailTags ? '  <td class="py-1.5 px-2">' + tailCellHtml + '</td>' : '') +
            '  <td class="py-1.5 px-2">' + psCellHtml + '</td>' +
            '</tr>'
          );
        }).join('') +
        '      </tbody>' +
        '    </table>' +
        '  </div>' +
        '</details>'
      : '';

    return (
      '<div class="space-y-3">' +
      '  <div id="sp-phylo-top" class="space-y-2.5">' +
      mobilePhyloSwitcher +
      '    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
      topGridHtml +
      '    </div>' +
      jumpBarHtml +
      '  </div>' +
      '  <div id="sp-node-inspector" class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
      '    <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--card-border)] pb-2">' +
      '        <h3 class="text-sm font-semibold text-[var(--foreground)]">Lineage: ' + esc(selNode ? selNode.id : '—') + '</h3>' +
      '        <div class="flex flex-wrap items-center gap-2">' +
      '          <span class="text-xs font-mono text-[var(--muted-foreground)]">' + (selNode && selNode.is_leaf ? 'Daughter Language' : (selNode && selNode.is_root ? 'Proto-Root' : 'Proto-Node')) + ' · t=' + fmtNum(selNode && selNode.t_end_ky, 2) + ' ky</span>' +
      '          <button type="button" id="sp-back-to-diagram-btn" class="lg:hidden px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--foreground)]"><span aria-hidden="true">↑</span> Back to Diagram</button>' +
      '        </div>' +
      '      </div>' +
      '      <div class="text-xs text-[var(--muted-foreground)]">' + esc(geoSummary) + '</div>' +
      nodeMetaPillsHtml +
      '      <div><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Phoneme Inventory (' + esc(selInvCount) + ')</div><div class="flex flex-wrap gap-1">' + invHtml + '</div></div>' +
      '      <div><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Tonal System</div><div class="flex flex-wrap gap-1">' + tonesHtml + '</div>' + toneMetaHtml + '</div>' +
      '    </div>' +
      '    <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--card-border)] pb-2">' +
      '        <h3 class="text-sm font-semibold text-[var(--foreground)]">Ordered Sound Changes on Branch: ' + esc(selBranch ? (selBranch.parent_id + ' → ' + selBranch.child_id) : 'Proto-Root (no incoming branch)') + '</h3>' +
      '        <div class="flex flex-wrap items-center gap-1.5"><span class="text-xs font-mono text-[var(--muted-foreground)]">' + esc(bRules.length) + ' sound laws · ' + esc(nonRuleEvents.length) + ' other events</span>' + (branchMorphPills.length ? ' ' + branchMorphPills.join(' ') : '') + '</div>' +
      '      </div>' +
      branchProsodyCalloutHtml +
      branchTailCalloutHtml +
      '      <div class="space-y-1.5">' + rulesHtml + '</div>' +
      '      <div class="pt-2 border-t border-[var(--card-border)]"><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Branch Events (Contact, Morphology, Shifts — click a concept to trace)</div>' + eventsHtml + '</div>' +
      '    </div>' +
      '  </div>' +
      prosodyMatrixHtml +
      '</div>'
    );
  }

  function wireGeoPanZoom(fam) {
    const geoWrap = document.getElementById('sp-geo-wrap');
    if (!geoWrap || geoWrap.dataset.panWired === '1') return;
    geoWrap.dataset.panWired = '1';

    geoWrap.addEventListener('wheel', ev => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.18 : (1 / 1.18);
      state.geoZoom = Math.max(0.4, Math.min(6.0, state.geoZoom * factor));
      updateGeoSvgOnly(curFam() || fam);
    }, { passive: false });

    const activePointers = new Map();
    let gestureMode = 'idle';
    let moved = false;
    let startX = 0, startY = 0, origPanX = 0, origPanY = 0;
    let pinchStartDist = 1, pinchStartZoom = 1, pinchStartMidX = 0, pinchStartMidY = 0, pinchOrigPanX = 0, pinchOrigPanY = 0;
    let lastTapTime = 0, lastTapX = 0, lastTapY = 0;

    function getScaleX() {
      const svgEl = document.getElementById('sp-geo-svg');
      const rect = (svgEl || geoWrap).getBoundingClientRect();
      const vbW = state.mapExpanded ? 960 : 640;
      return rect.width > 0 ? (vbW / rect.width) : 1;
    }

    function beginSinglePan() {
      const first = activePointers.values().next().value;
      if (!first) return;
      gestureMode = 'pan';
      startX = first.x;
      startY = first.y;
      origPanX = state.geoPanX;
      origPanY = state.geoPanY;
    }

    function beginPinch() {
      const pts = Array.from(activePointers.values());
      if (pts.length < 2) return;
      const p1 = pts[0], p2 = pts[1];
      gestureMode = 'pinch';
      pinchStartDist = Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y));
      pinchStartZoom = state.geoZoom;
      pinchStartMidX = (p1.x + p2.x) * 0.5;
      pinchStartMidY = (p1.y + p2.y) * 0.5;
      pinchOrigPanX = state.geoPanX;
      pinchOrigPanY = state.geoPanY;
    }

    geoWrap.addEventListener('dblclick', ev => {
      if (ev.target && ev.target.closest && ev.target.closest('[data-geo-node]')) return;
      resetGeoCamera();
      updateGeoSvgOnly(curFam() || fam);
    });

    geoWrap.addEventListener('pointerdown', ev => {
      if (ev.button !== undefined && ev.button !== 0) return;
      if (ev.target && ev.target.closest && ev.target.closest('[data-geo-node]')) return;
      const pid = ev.pointerId !== undefined ? ev.pointerId : 0;
      activePointers.set(pid, { x: ev.clientX, y: ev.clientY });
      if (geoWrap.setPointerCapture) {
        try { geoWrap.setPointerCapture(ev.pointerId); } catch (_) {}
      }
      if (activePointers.size === 1) {
        moved = false;
        beginSinglePan();
      } else if (activePointers.size >= 2) {
        moved = true;
        beginPinch();
      }
      geoWrap.classList.add('cursor-grabbing');
      const curSvg = document.getElementById('sp-geo-svg');
      if (curSvg) curSvg.classList.add('cursor-grabbing');
    });

    geoWrap.addEventListener('pointermove', ev => {
      const pid = ev.pointerId !== undefined ? ev.pointerId : 0;
      if (!activePointers.has(pid)) return;
      activePointers.set(pid, { x: ev.clientX, y: ev.clientY });
      const scaleX = getScaleX();

      if (activePointers.size >= 2) {
        if (gestureMode !== 'pinch') beginPinch();
        const pts = Array.from(activePointers.values());
        const p1 = pts[0], p2 = pts[1];
        const dist = Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y));
        const midX = (p1.x + p2.x) * 0.5;
        const midY = (p1.y + p2.y) * 0.5;
        state.geoZoom = Math.max(0.4, Math.min(6.0, pinchStartZoom * (dist / pinchStartDist)));
        state.geoPanX = pinchOrigPanX + (midX - pinchStartMidX) * scaleX;
        state.geoPanY = pinchOrigPanY + (midY - pinchStartMidY) * scaleX;
        moved = true;
      } else if (gestureMode === 'pan') {
        const dx = (ev.clientX - startX) * scaleX;
        const dy = (ev.clientY - startY) * scaleX;
        if (Math.hypot(dx, dy) > 3) moved = true;
        state.geoPanX = origPanX + dx;
        state.geoPanY = origPanY + dy;
      } else {
        return;
      }
      updateGeoSvgOnly(curFam() || fam);
      const newSvg = document.getElementById('sp-geo-svg');
      if (newSvg) newSvg.classList.add('cursor-grabbing');
    });

    const endDrag = ev => {
      const pid = ev && ev.pointerId !== undefined ? ev.pointerId : 0;
      const hadPointer = activePointers.delete(pid);
      if (ev && ev.pointerId !== undefined && geoWrap.releasePointerCapture) {
        try { geoWrap.releasePointerCapture(ev.pointerId); } catch (_) {}
      }
      if (!hadPointer && gestureMode === 'idle') return;

      if (activePointers.size === 1) {
        beginSinglePan();
        return;
      }
      if (activePointers.size >= 2) {
        beginPinch();
        return;
      }

      const wasMoved = moved;
      gestureMode = 'idle';
      geoWrap.classList.remove('cursor-grabbing');
      const curSvg = document.getElementById('sp-geo-svg');
      if (curSvg) curSvg.classList.remove('cursor-grabbing');

      if (!wasMoved && ev && ev.type === 'pointerup' && ev.pointerType === 'touch') {
        const now = Date.now();
        if (now - lastTapTime < 320 && Math.hypot((ev.clientX || 0) - lastTapX, (ev.clientY || 0) - lastTapY) < 28) {
          lastTapTime = 0;
          resetGeoCamera();
          updateGeoSvgOnly(curFam() || fam);
          return;
        }
        lastTapTime = now;
        lastTapX = ev.clientX || 0;
        lastTapY = ev.clientY || 0;
      }

      if (wasMoved) {
        updateGeoSvgOnly(curFam() || fam);
      }
    };
    geoWrap.addEventListener('pointerup', endDrag);
    geoWrap.addEventListener('pointercancel', endDrag);
  }

  function updateGeoSvgOnly(fam) {
    const geoWrap = document.getElementById('sp-geo-wrap');
    if (geoWrap) {
      geoWrap.innerHTML = buildGeoMapSvg(fam).svg;
      wireGeoClickAndPan(fam);
    }
  }

  function wireGeoClickAndPan(fam) {
    const geoWrap = document.getElementById('sp-geo-wrap');
    if (!geoWrap) return;
    geoWrap.querySelectorAll('[data-geo-node]').forEach(el => {
      el.addEventListener('click', () => {
        const nid = el.getAttribute('data-geo-node');
        const bid = el.getAttribute('data-geo-branch');
        state.selectedNodeId = nid;
        state.selectedBranchId = bid || null;
        renderContent();
      });
    });
    wireGeoPanZoom(fam);
  }

  function wirePhyloSvgHandlers(fam) {
    const cladoWrap = document.getElementById('sp-clado-wrap');
    if (cladoWrap) {
      cladoWrap.querySelectorAll('[data-node-id]').forEach(el => {
        el.addEventListener('click', () => {
          const nid = el.getAttribute('data-node-id');
          state.selectedNodeId = nid;
          const node = (fam.tree.nodes || []).find(n => n.id === nid);
          if (node && node.parent_id) {
            state.selectedBranchId = node.parent_id + '->' + node.id;
          } else {
            state.selectedBranchId = null;
          }
          renderContent();
        });
      });

      cladoWrap.querySelectorAll('[data-branch-id]').forEach(el => {
        el.addEventListener('click', () => {
          const bid = el.getAttribute('data-branch-id');
          state.selectedBranchId = bid;
          const branch = (fam.tree.branches || []).find(b => b.id === bid);
          if (branch) state.selectedNodeId = branch.child_id;
          renderContent();
        });
      });
    }

    wireGeoClickAndPan(fam);
  }

  function updatePhyloTimeVisuals(fam, syncSlider) {
    const cladoWrap = document.getElementById('sp-clado-wrap');
    const geoWrap = document.getElementById('sp-geo-wrap');
    const readout = document.getElementById('sp-time-readout');
    const slider = document.getElementById('sp-time-slider');
    const playBtn = document.getElementById('sp-play-btn');
    const maxT = Number(fam.tree.root_depth_ky || 1);

    if (cladoWrap) cladoWrap.innerHTML = buildCladogramSvg(fam);
    if (geoWrap) geoWrap.innerHTML = buildGeoMapSvg(fam).svg;
    if (readout) readout.textContent = 't = ' + state.timeKy.toFixed(2) + ' / ' + maxT.toFixed(2) + ' ky';
    if (syncSlider && slider) slider.value = state.timeKy.toFixed(3);
    if (playBtn) playBtn.textContent = state.playing ? '⏸ Pause' : '▶ Play';
    wirePhyloSvgHandlers(fam);
  }

  function wirePhyloEvents(fam) {
    const container = document.getElementById('sp-content');
    if (!container) return;

    wirePhyloSvgHandlers(fam);

    container.querySelectorAll('[data-phylo-view]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.mobilePhyloView = btn.getAttribute('data-phylo-view') || 'both';
        renderContent();
      });
    });

    const cladoScrollBtn = document.getElementById('sp-clado-scroll-btn');
    if (cladoScrollBtn) {
      cladoScrollBtn.addEventListener('click', () => {
        state.mobileTreeFit = false;
        renderContent();
      });
    }
    const cladoFitBtn = document.getElementById('sp-clado-fit-btn');
    if (cladoFitBtn) {
      cladoFitBtn.addEventListener('click', () => {
        state.mobileTreeFit = true;
        renderContent();
      });
    }

    const jumpInspectorBtn = document.getElementById('sp-jump-inspector-btn');
    if (jumpInspectorBtn) {
      jumpInspectorBtn.addEventListener('click', () => smoothScrollToId('sp-node-inspector'));
    }
    const backToDiagramBtn = document.getElementById('sp-back-to-diagram-btn');
    if (backToDiagramBtn) {
      backToDiagramBtn.addEventListener('click', () => smoothScrollToId('sp-phylo-top'));
    }

    const toggleLoans = document.getElementById('sp-toggle-loans');
    if (toggleLoans) {
      toggleLoans.addEventListener('change', () => {
        state.showLoanArcs = toggleLoans.checked;
        updatePhyloTimeVisuals(fam, false);
      });
    }

    const modeFit = document.getElementById('sp-geo-mode-fit');
    if (modeFit) {
      modeFit.addEventListener('click', () => {
        state.geoViewMode = 'fit';
        resetGeoCamera();
        renderContent();
      });
    }
    const modeWorld = document.getElementById('sp-geo-mode-world');
    if (modeWorld) {
      modeWorld.addEventListener('click', () => {
        state.geoViewMode = 'world';
        resetGeoCamera();
        renderContent();
      });
    }
    const zIn = document.getElementById('sp-geo-zoom-in');
    if (zIn) {
      zIn.addEventListener('click', () => {
        state.geoZoom = Math.min(6.0, state.geoZoom * 1.3);
        updateGeoSvgOnly(fam);
      });
    }
    const zOut = document.getElementById('sp-geo-zoom-out');
    if (zOut) {
      zOut.addEventListener('click', () => {
        state.geoZoom = Math.max(0.4, state.geoZoom / 1.3);
        updateGeoSvgOnly(fam);
      });
    }
    const zReset = document.getElementById('sp-geo-zoom-reset');
    if (zReset) {
      zReset.addEventListener('click', () => {
        resetGeoCamera();
        updateGeoSvgOnly(fam);
      });
    }
    const expandBtn = document.getElementById('sp-map-expand-btn');
    if (expandBtn) {
      expandBtn.addEventListener('click', () => {
        state.mapExpanded = !state.mapExpanded;
        renderContent();
      });
    }

    // Cross-tab continuity: jump from Branch Events or Rule Extension samples straight into Tab 2
    container.querySelectorAll('[data-jump-concept]').forEach(btn => {
      btn.addEventListener('click', () => {
        stopPlayback();
        const cid = btn.getAttribute('data-jump-concept');
        const nid = btn.getAttribute('data-jump-node');
        if (cid) {
          state.selectedConceptId = cid;
          state.conceptFilter = 'all';
          state.conceptSearch = '';
        }
        if (nid) state.traceTargetNodeId = nid;
        state.tab = 'concept';
        state.tabUserChanged = true;
        if (isNarrowViewport()) state.mobileConceptPane = 'trace';
        renderAll();
      });
    });

    // Clickable rows in Node & Leaf Prosody / Syllable Grammar Overview table
    container.querySelectorAll('[data-select-lineage]').forEach(tr => {
      const activateLineage = () => {
        const nid = tr.getAttribute('data-select-lineage');
        if (!nid) return;
        state.selectedNodeId = nid;
        const node = (fam.tree.nodes || []).find(n => n.id === nid);
        state.selectedBranchId = (node && node.parent_id) ? (node.parent_id + '->' + node.id) : null;
        renderContent();
      };
      tr.addEventListener('click', activateLineage);
      tr.addEventListener('keydown', ev => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          activateLineage();
        }
      });
    });

    const slider = document.getElementById('sp-time-slider');
    if (slider) {
      slider.addEventListener('input', () => {
        stopPlayback();
        state.timeKy = Number(slider.value);
        updatePhyloTimeVisuals(fam, false);
      });
    }

    const playBtn = document.getElementById('sp-play-btn');
    if (playBtn) {
      playBtn.addEventListener('click', () => {
        if (state.playing) {
          stopPlayback();
          updatePhyloTimeVisuals(fam, true);
          return;
        }
        const maxT = Number(fam.tree.root_depth_ky || 1);
        if (state.timeKy >= maxT - 0.01) state.timeKy = 0;
        state.playing = true;
        updatePhyloTimeVisuals(fam, true);
        state.playTimer = setInterval(() => {
          state.timeKy = Math.min(maxT, state.timeKy + maxT / 45);
          if (state.timeKy >= maxT - 1e-6) {
            state.timeKy = maxT;
            stopPlayback();
          }
          updatePhyloTimeVisuals(fam, true);
        }, 120);
      });
    }
  }

  // -------------------------------------------------------------------------
  // TAB 2: Concept & Word-State Evolution Trace
  // -------------------------------------------------------------------------
  function renderConceptTab(fam) {
    const concepts = fam.concepts || [];
    const hasAnyGloss = concepts.some(c => Boolean(c.debug_gloss));
    const q = state.conceptSearch.trim().toLowerCase();
    const filtered = concepts.filter(c => {
      if (state.conceptFilter === 'loan' && !c.has_loan) return false;
      if (state.conceptFilter === 'sem_shift' && !c.has_sem_shift) return false;
      if (state.conceptFilter === 'compound' && !c.has_compound) return false;
      if (state.conceptFilter === 'paradigm' && !c.has_paradigm) return false;
      if (state.conceptFilter === 'noise' && !c.has_noise) return false;
      if (q) {
        const hay = (c.id + ' ' + (c.name || '') + ' ' + (c.root_etymon_id || '') + ' ' + (c.root_blind_cog_id || '')).toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (!filtered.some(c => c.id === state.selectedConceptId) && filtered.length) {
      state.selectedConceptId = filtered[0].id;
    }
    const selConcept = filtered.length
      ? (filtered.find(c => c.id === state.selectedConceptId) || filtered[0])
      : null;
    const cid = selConcept ? selConcept.id : null;
    const formsByNode = (cid && fam.forms && fam.forms[cid]) || {};
    const nodes = fam.tree.nodes || [];

    // Compute ancestor path first so Forms Across Tree highlights the whole root-to-target lineage!
    const tracePath = state.traceTargetNodeId ? getAncestorPath(fam, state.traceTargetNodeId) : [];
    const ancestorIds = new Set(tracePath.map(n => n.id));
    const pathBranches = new Set();
    for (let i = 1; i < tracePath.length; i++) {
      pathBranches.add(tracePath[i - 1].id + '->' + tracePath[i].id);
    }

    const totalParadigmCells = (cid && fam.paradigms && fam.paradigms.by_concept && fam.paradigms.by_concept[cid] && fam.paradigms.by_concept[cid].cells_order)
      ? fam.paradigms.by_concept[cid].cells_order.length
      : 0;

    const filterButtons = [
      { id: 'all', label: 'All (' + concepts.length + ')' },
      { id: 'loan', label: 'Borrowings' },
      { id: 'sem_shift', label: 'Semantic Shift' },
      { id: 'compound', label: 'Compound' },
      { id: 'paradigm', label: 'Paradigm' },
      { id: 'noise', label: 'Noise' }
    ].map(f => {
      const act = state.conceptFilter === f.id;
      const cls = act
        ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)] font-semibold'
        : 'bg-[var(--content)] text-[var(--foreground)] border-[var(--border)] hover:bg-[var(--accent)] font-medium';
      return '<button type="button" data-cfilter="' + f.id + '" aria-pressed="' + (act ? 'true' : 'false') + '" class="sp-btn shrink-0 px-2.5 py-1 rounded-md border text-xs whitespace-nowrap ' + cls + '">' + esc(f.label) + '</button>';
    }).join('');

    const conceptOptions = filtered.length
      ? filtered.map(c => {
          const label = state.showGroundTruth
            ? (c.id + (c.debug_gloss ? ' (' + c.debug_gloss + ')' : '') + ' · ' + (c.root_etymon_id || ''))
            : (c.id + ' · ' + (c.root_blind_cog_id || ''));
          const marks = [
            c.has_loan ? 'L' : '',
            c.has_sem_shift ? 'S' : '',
            c.has_compound ? 'C' : '',
            c.has_noise ? 'N' : ''
          ].filter(Boolean).join('');
          return '<option value="' + esc(c.id) + '"' + (c.id === cid ? ' selected' : '') + '>' + esc(label + (marks ? ' [' + marks + ']' : '')) + '</option>';
        }).join('')
      : '<option value="" disabled selected>No concepts match current filter</option>';

    // Table of forms at every internal node and leaf with ancestor-path left accent bar
    const rowsHtml = nodes.map(n => {
      const flist = formsByNode[n.id] || [];
      const isTraceTarget = n.id === state.traceTargetNodeId;
      const onAncestorPath = ancestorIds.has(n.id);
      const indentPx = (Number(n.depth) || 0) * 14;
      const rowCls = (isTraceTarget ? 'sp-row-active ' : '') + (onAncestorPath ? 'sp-row-ancestor' : '');
      if (!flist.length) {
        return '<tr class="' + rowCls + '">' +
          '<td class="py-1.5 px-2 text-xs font-mono whitespace-nowrap" style="padding-left:' + (8 + indentPx) + 'px">' + esc(n.id) + '</td>' +
          '<td colspan="4" class="py-1.5 px-2 text-xs text-[var(--muted-foreground)]">—</td></tr>';
      }
      return flist.map((f, fIdx) => {
        const cogLabel = state.showGroundTruth ? (f.etymon_id || '—') : (f.blind_cog_id || '—');
        const fPills = collectV03ProvenancePills(f);
        const actionBadge = isTraceTarget
          ? '<span class="ml-1.5 inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">Tracing ✓</span>'
          : '<span class="ml-1.5 text-[11px] font-medium text-[var(--primary)] opacity-70">Trace →</span>';
        const nodeStressHint = (n.is_leaf && n.stress_transcribed === true)
          ? ' <span class="text-[var(--chart-5)] font-bold" title="Primary stress (ˈ) transcribed in leaf doculect">ˈ</span>'
          : ((!n.is_leaf && n.stress_system === 'lexical')
              ? ' <span class="text-[10px] text-[var(--chart-5)]" title="Lexical contrastive stress node">ˈlex</span>'
              : '');
        return (
          '<tr data-trace-node="' + esc(n.id) + '" tabindex="0" role="button" aria-label="Trace derivation to ' + esc(n.id) + '" class="sp-row-hoverable cursor-pointer ' + rowCls + '">' +
          '  <td class="py-1.5 px-2 text-xs font-mono whitespace-nowrap" style="padding-left:' + (8 + indentPx) + 'px">' +
          '    <span class="' + (n.is_leaf ? 'font-semibold text-[var(--foreground)]' : (onAncestorPath ? 'font-medium text-[var(--primary)]' : 'text-[var(--muted-foreground)]')) + '">' +
          (n.is_leaf ? '└ ' : '▸ ') + esc(n.id) + (fIdx > 0 ? ' (syn)' : '') + '</span>' + nodeStressHint +
          '  </td>' +
          '  <td class="py-1.5 px-2 text-xs font-mono tabular-nums text-[var(--muted-foreground)] whitespace-nowrap">' + fmtNum(n.t_end_ky, 2) + ' ky</td>' +
          '  <td class="py-1.5 px-2 text-xs font-mono font-semibold text-[var(--foreground)] whitespace-nowrap">' + renderFormSurfaceHtml(f, n.is_leaf) + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap">' + renderMorphTokens(f.tokens, f.slices, true, f.stressed_token_index, f.secondary_stressed_token_indices) + '</td>' +
          '  <td class="py-1.5 px-2 text-xs whitespace-nowrap">' +
          '    <span class="font-mono text-[var(--muted-foreground)] mr-1.5">' + esc(cogLabel) + '</span>' +
          renderBadges(f.badges) +
          (fPills.length ? ' ' + fPills.join(' ') : '') +
          actionBadge +
          '  </td>' +
          '</tr>'
        );
      }).join('');
    }).join('');

    // Step-by-Step Root-to-Leaf Derivation Trace
    const allSteps = (cid && fam.derivation_steps && fam.derivation_steps[cid]) || [];
    const pathStepsByBranch = {};
    allSteps.forEach(st => {
      if (pathBranches.has(st.branch_id)) {
        (pathStepsByBranch[st.branch_id] = pathStepsByBranch[st.branch_id] || []).push(st);
      }
    });

    const traceHtml = tracePath.map((node, idx) => {
      const flist = formsByNode[node.id] || [];
      const f = flist[0];
      const prevNode = idx > 0 ? tracePath[idx - 1] : null;
      const inBranch = prevNode ? (prevNode.id + '->' + node.id) : null;
      const branchLabel = prevNode ? (prevNode.id + ' → ' + node.id) : '';
      const steps = inBranch ? (pathStepsByBranch[inBranch] || []) : [];

      const stepsBlock = inBranch
        ? (steps.length
            ? steps.map(st => {
                const cells = Array.isArray(st.affected_cells) ? st.affected_cells : [];
                let cellsNote = '';
                if (cells.length > 1) {
                  cellsNote = (totalParadigmCells > 1 && cells.length >= totalParadigmCells)
                    ? ('across all ' + cells.length + ' paradigm cells')
                    : ('across ' + cells.length + ' paradigm cells');
                } else if (cells.length === 1 && !st.affects_citation) {
                  cellsNote = humanCellHeader(cells[0]) + ' cell';
                }
                const starBefore = (prevNode && !prevNode.is_leaf) ? '*' : '';
                const starAfter = (!node.is_leaf) ? '*' : '';
                const arrowHtml = (st.before_form && st.after_form)
                  ? '<div class="font-mono text-xs text-[var(--foreground)] font-semibold break-words">' +
                    renderPrimaryStressText(starBefore + st.before_form) + ' <span class="text-[var(--primary)] mx-1">→</span> ' + renderPrimaryStressText(starAfter + st.after_form) +
                    '</div>'
                  : '';
                const summaryText = st.summary || st.note || '';
                const techHtml = (state.showTechIds && !state.presentationMode)
                  ? '<div class="mt-1 pt-1 border-t border-[var(--card-border)] text-[11px] font-mono text-[var(--muted-foreground)] break-all space-y-0.5">' +
                    '<div>event=' + esc(st.event_id) + ' · tag=' + esc(st.tag) + (st.synthesized ? ' · synthesized' : '') + '</div>' +
                    (st.src_form || st.dst_form ? '<div>' + escHtmlWithTones(st.src_form || '—') + ' → ' + escHtmlWithTones(st.dst_form || '—') + '</div>' : '') +
                    (st.raw_note ? '<div>raw: ' + escHtmlWithTones(st.raw_note) + '</div>' : '') +
                    '</div>'
                  : '';

                const stepPills = collectV03ProvenancePills(st).concat(collectV04MorphPills(st, st.tag));

                return (
                  '<div class="ml-4 pl-3 border-l-2 border-[var(--primary)] py-1.5 text-xs space-y-1 min-w-0 overflow-hidden">' +
                  '  <div class="flex flex-wrap items-center gap-1.5">' +
                  '    <span class="px-1.5 py-0.5 rounded font-semibold border ' + badgeColorClass(st.tag) + '">' + esc(humanTag(st.tag)) + '</span>' +
                  '    <span class="font-mono text-[var(--muted-foreground)]">@ ' + fmtNum(st.time_ky, 2) + ' ky</span>' +
                  (cellsNote ? '<span class="px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--muted-foreground)] text-[11px]">' + esc(cellsNote) + '</span>' : '') +
                  (stepPills.length ? stepPills.join(' ') : '') +
                  '  </div>' +
                  (st.rule_dsl ? '<div class="font-mono text-xs text-[var(--code-foreground)] break-words">' + escHtmlWithTones(st.rule_dsl) + '</div>' : '') +
                  arrowHtml +
                  (summaryText ? '<div class="text-[var(--muted-foreground)] break-words">' + escHtmlWithTones(summaryText) + '</div>' : '') +
                  techHtml +
                  '</div>'
                );
              }).join('')
            : '<div class="ml-4 pl-3 border-l-2 border-[var(--border)] py-1 text-xs text-[var(--muted-foreground)]">' + esc(branchLabel) + ' · Inherited unchanged</div>')
        : '';

      const nodeCardPills = f ? collectV03ProvenancePills(f) : [];
      const nodeProsodyBits = [];
      if (node.stress_system) nodeProsodyBits.push(humanStressSystem(node.stress_system));
      if (node.syllable_grammar) nodeProsodyBits.push((node.syllable_grammar.label || '') + ' (' + node.syllable_grammar.max_onset + ',' + node.syllable_grammar.max_coda + ')');
      if (node.is_leaf && node.stress_transcribed !== undefined) nodeProsodyBits.push(node.stress_transcribed ? 'ˈ transcribed' : 'unmarked');
      const nodeCard =
        '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)] overflow-hidden min-w-0">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2">' +
        '    <span class="text-xs font-mono font-semibold text-[var(--foreground)]">' + esc(node.id) + (node.is_root ? ' (Proto-Root)' : (node.is_leaf ? ' (Daughter)' : ' (Proto-Node)')) + '</span>' +
        '    <span class="text-xs font-mono text-[var(--muted-foreground)]">' + (nodeProsodyBits.length ? (esc(nodeProsodyBits.join(' · ')) + ' · ') : '') + 't = ' + fmtNum(node.t_end_ky, 2) + ' ky</span>' +
        '  </div>' +
        (f
          ? '<div class="mt-1.5 flex flex-wrap items-center gap-2">' +
            '  <span class="text-sm font-mono font-bold text-[var(--foreground)]">' + renderFormSurfaceHtml(f, node.is_leaf) + '</span>' +
            '  <div>' + renderMorphTokens(f.tokens, f.slices, false, f.stressed_token_index, f.secondary_stressed_token_indices) + '</div>' +
            renderBadges(f.badges) +
            (nodeCardPills.length ? nodeCardPills.join(' ') : '') +
            '</div>'
          : '<div class="mt-1 text-xs text-[var(--muted-foreground)]">Unattested</div>') +
        '</div>';

      return stepsBlock + nodeCard;
    }).join('');

    const donatedNoteHtml = (selConcept && Array.isArray(selConcept.donated_to_compounds) && selConcept.donated_to_compounds.length)
      ? '<div class="pt-2 border-t border-[var(--card-border)] text-xs text-[var(--muted-foreground)]">Note: this stem also contributed to compound forms in <span class="font-mono">' + esc(selConcept.donated_to_compounds.join(', ')) + '</span>.</div>'
      : '';

    const legendItems = [
      ['Root', 'root'], ['Prefix', 'prefix'], ['Suffix', 'suffix'], ['Compound Stem', 'compound_stem'], ['Reduplicant', 'reduplicant']
    ].map(([lbl, r]) =>
      '<span class="inline-flex items-center gap-1 text-xs text-[var(--muted-foreground)]"><span class="inline-block w-2.5 h-2.5 rounded-sm" style="background:' + roleColorVar(r) + '"></span>' + esc(lbl) + '</span>'
    ).join(' ');

    const formsPaneVisCls = state.mobileConceptPane === 'trace' ? 'hidden lg:block' : 'block';
    const tracePaneVisCls = state.mobileConceptPane === 'forms' ? 'hidden lg:block' : 'block';
    const mobilePaneSwitcher =
      '<div class="lg:hidden flex items-center gap-1 p-1 rounded-lg bg-[var(--card)] border border-[var(--border)]" role="group" aria-label="Concept mobile view">' +
      '  <button type="button" data-concept-pane="forms" aria-pressed="' + (state.mobileConceptPane === 'forms' ? 'true' : 'false') + '" class="flex-1 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ' +
      (state.mobileConceptPane === 'forms' ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'text-[var(--muted-foreground)] hover:text-[var(--foreground)]') + '">Tree Forms</button>' +
      '  <button type="button" data-concept-pane="trace" aria-pressed="' + (state.mobileConceptPane === 'trace' ? 'true' : 'false') + '" class="flex-1 px-2.5 py-1.5 rounded-md text-xs font-medium transition-colors ' +
      (state.mobileConceptPane === 'trace' ? 'bg-[var(--primary)] text-[var(--primary-foreground)]' : 'text-[var(--muted-foreground)] hover:text-[var(--foreground)]') + '">Derivation Trace (' + esc(state.traceTargetNodeId || '—') + ')</button>' +
      '</div>';

    const bodyHtml = filtered.length
      ? (
          mobilePaneSwitcher +
          '  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
          '    <div id="sp-concept-forms-card" class="' + formsPaneVisCls + ' lg:col-span-6 xl:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
          '      <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
          '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Forms Across Tree (' + esc(cid || '—') + ')</h2>' +
          '        <span class="sp-hint-pill">Click any row to trace →</span>' +
          '      </div>' +
          '      <div class="sp-table-scroll" role="region" tabindex="0" aria-label="Forms across tree">' +
          '        <table class="sp-sticky-table sp-has-sticky-col w-full text-left">' +
          '          <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
          '            <th class="py-1.5 px-2 whitespace-nowrap">Node</th><th class="py-1.5 px-2 whitespace-nowrap">Time</th><th class="py-1.5 px-2 whitespace-nowrap">Form</th><th class="py-1.5 px-2 whitespace-nowrap">Morpheme Structure</th><th class="py-1.5 px-2 whitespace-nowrap">' + (state.showGroundTruth ? 'Etymon' : 'Cognate Set') + ' / Events</th>' +
          '          </tr></thead>' +
          '          <tbody>' + rowsHtml + '</tbody>' +
          '        </table>' +
          '      </div>' +
          '    </div>' +
          '    <div id="sp-concept-trace-card" class="' + tracePaneVisCls + ' lg:col-span-6 xl:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0 overflow-hidden space-y-2">' +
          '      <button type="button" id="sp-back-to-forms-btn" class="lg:hidden w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-md border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--foreground)]"><span aria-hidden="true">←</span> Back to Forms Across Tree</button>' +
          '      <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
          '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Root-to-Leaf Derivation Trace</h2>' +
          '        <div class="flex flex-wrap items-center gap-2 min-w-0">' +
          '          <select id="sp-trace-node-select" aria-label="Derivation target lineage" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)] max-w-full min-w-0">' +
          nodes.map(n => '<option value="' + esc(n.id) + '"' + (n.id === state.traceTargetNodeId ? ' selected' : '') + '>' + esc(n.id + (n.is_leaf ? ' (daughter)' : '')) + '</option>').join('') +
          '          </select>' +
          '        </div>' +
          '      </div>' +
          '      <div class="space-y-1.5 overflow-hidden">' + traceHtml + '</div>' +
          donatedNoteHtml +
          '    </div>' +
          '  </div>'
        )
      : '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 text-xs text-[var(--muted-foreground)]">No concepts match current filter. Clear the search query or switch back to "All" to inspect forms and derivations.</div>';

    const revealLabel = hasAnyGloss ? 'Reveal Ground-Truth Etyma & Glosses' : 'Reveal Ground-Truth Etyma';

    return (
      '<div class="space-y-3">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">' +
      '    <div class="flex flex-wrap items-center justify-between gap-2 min-w-0">' +
      '      <div class="flex flex-wrap items-center gap-2 flex-1 min-w-0">' +
      '        <input id="sp-concept-search" type="search" aria-label="Search concept or etymon" value="' + esc(state.conceptSearch) + '" placeholder="Search concept or etymon..." class="order-1 flex-1 min-w-[140px] max-w-full px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs text-[var(--foreground)]" />' +
      '        <button id="sp-mobile-filters-btn" type="button" aria-expanded="' + (state.mobileFiltersOpen ? 'true' : 'false') + '" aria-controls="sp-concept-secondary" class="order-2 sm:hidden shrink-0 px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-medium text-[var(--foreground)]">' + (state.mobileFiltersOpen ? 'Options <span aria-hidden="true">▴</span>' : 'Options <span aria-hidden="true">▾</span>') + '</button>' +
      '        <select id="sp-concept-select" aria-label="Select concept" class="order-3 sm:order-2 w-full sm:w-auto px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)] max-w-full min-w-0"' + (filtered.length ? '' : ' disabled') + '>' + conceptOptions + '</select>' +
      '      </div>' +
      '    </div>' +
      '    <div class="sp-hscroll items-center gap-1.5 pb-0.5" role="group" aria-label="Concept filters">' + filterButtons + '</div>' +
      '    <div id="sp-concept-secondary" class="' + (state.mobileFiltersOpen ? 'flex' : 'hidden') + ' sm:flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-[var(--card-border)]">' +
      '      <div class="flex flex-wrap items-center gap-2">' +
      '        <label class="sp-btn inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--foreground)] cursor-pointer">' +
      '          <input id="sp-toggle-truth" type="checkbox" class="accent-[var(--primary)]"' + (state.showGroundTruth ? ' checked' : '') + ' />' +
      '          <span>' + esc(revealLabel) + '</span>' +
      '        </label>' +
      (!state.presentationMode
        ? '        <label class="sp-btn inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--muted-foreground)] cursor-pointer">' +
          '          <input id="sp-toggle-tech-ids" type="checkbox" class="accent-[var(--primary)]"' + (state.showTechIds ? ' checked' : '') + ' />' +
          '          <span>Show technical IDs</span>' +
          '        </label>'
        : '') +
      '      </div>' +
      '      <div class="flex flex-wrap items-center gap-2.5">' + legendItems + '</div>' +
      '    </div>' +
      '  </div>' +
      bodyHtml +
      '</div>'
    );
  }

  function wireConceptEvents() {
    const searchEl = document.getElementById('sp-concept-search');
    if (searchEl) {
      searchEl.addEventListener('input', () => {
        state.conceptSearch = searchEl.value;
        renderContent();
        const again = document.getElementById('sp-concept-search');
        if (again) { again.focus(); again.setSelectionRange(again.value.length, again.value.length); }
      });
    }
    const selEl = document.getElementById('sp-concept-select');
    if (selEl) {
      selEl.addEventListener('change', () => {
        state.selectedConceptId = selEl.value;
        renderContent();
      });
    }
    const mobileFiltersBtn = document.getElementById('sp-mobile-filters-btn');
    if (mobileFiltersBtn) {
      mobileFiltersBtn.addEventListener('click', () => {
        state.mobileFiltersOpen = !state.mobileFiltersOpen;
        renderContent();
      });
    }
    document.querySelectorAll('[data-concept-pane]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.mobileConceptPane = btn.getAttribute('data-concept-pane') || 'forms';
        renderContent();
      });
    });
    const backToFormsBtn = document.getElementById('sp-back-to-forms-btn');
    if (backToFormsBtn) {
      backToFormsBtn.addEventListener('click', () => {
        state.mobileConceptPane = 'forms';
        renderContent();
        smoothScrollToId('sp-concept-forms-card');
      });
    }
    const truthEl = document.getElementById('sp-toggle-truth');
    if (truthEl) {
      truthEl.addEventListener('change', () => {
        state.showGroundTruth = truthEl.checked;
        renderContent();
      });
    }
    const techEl = document.getElementById('sp-toggle-tech-ids');
    if (techEl) {
      techEl.addEventListener('change', () => {
        state.showTechIds = techEl.checked;
        renderContent();
      });
    }
    document.querySelectorAll('[data-cfilter]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.conceptFilter = btn.getAttribute('data-cfilter');
        renderContent();
      });
    });
    document.querySelectorAll('[data-trace-node]').forEach(tr => {
      const activateRow = () => {
        state.traceTargetNodeId = tr.getAttribute('data-trace-node');
        const narrow = isNarrowViewport();
        if (narrow) state.mobileConceptPane = 'trace';
        renderContent();
        if (narrow) smoothScrollToId('sp-concept-trace-card');
      };
      tr.addEventListener('click', activateRow);
      tr.addEventListener('keydown', ev => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          activateRow();
        }
      });
    });
    const traceSel = document.getElementById('sp-trace-node-select');
    if (traceSel) {
      traceSel.addEventListener('change', () => {
        state.traceTargetNodeId = traceSel.value;
        renderContent();
      });
    }
  }

  // -------------------------------------------------------------------------
  // TAB 3: Inflectional Paradigm Matrix
  // -------------------------------------------------------------------------
  function renderParadigmTab(fam) {
    const par = fam.paradigms || {};
    const pConcepts = par.concepts || [];
    if (!pConcepts.length) {
      return '<div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 text-xs text-[var(--muted-foreground)]">No inflectional paradigms recorded for this family (morphology profile: ' + esc(humanMorphology(par.profile)) + ').</div>';
    }
    if (!pConcepts.includes(state.paradigmConceptId)) {
      state.paradigmConceptId = pConcepts[0];
    }
    const cid = state.paradigmConceptId;
    const entry = par.by_concept[cid];
    const cellsOrder = entry.cells_order || [];
    const nodes = fam.tree.nodes || [];
    const rootId = fam.tree.root_id || (nodes[0] && nodes[0].id) || 'N00';
    const rootPar = (entry.by_node && entry.by_node[rootId]) || null;
    const rootCellsCount = rootPar
      ? (typeof rootPar.num_cells === 'number' ? rootPar.num_cells : Object.keys(rootPar.cells || {}).length)
      : null;
    const isProfileIsolating = String(par.profile || '').toLowerCase() === 'isolating';
    const isIsolatingInvariant = cellsOrder.length <= 1;
    const isIsolatingGrammaticalized = isProfileIsolating && cellsOrder.length > 1;

    const optionsHtml = pConcepts.map(c => {
      const e = par.by_concept[c];
      const nodeVals = Object.values(e.by_node || {});
      const counts = nodeVals.map(v => (typeof v.num_cells === 'number' ? v.num_cells : Object.keys(v.cells || {}).length));
      const minC = e.cell_count_min !== undefined ? Number(e.cell_count_min) : (counts.length ? Math.min(...counts) : (e.cells_order || []).length);
      const maxC = e.cell_count_max !== undefined ? Number(e.cell_count_max) : (counts.length ? Math.max(...counts) : (e.cells_order || []).length);
      const cellSpanText = minC !== maxC
        ? (minC + '–' + maxC + ' cells across tree')
        : (maxC + (maxC === 1 ? ' cell' : ' cells'));
      const allBadges = new Set();
      nodeVals.forEach(v => (v.badges || []).forEach(b => allBadges.add(b)));
      const hints = [];
      if (allBadges.has('CELL_GAIN') || allBadges.has('CELL_LOSS')) hints.push('cell evolution');
      if (allBadges.has('CLASS_SPLIT')) hints.push('class split');
      if (allBadges.has('ANALOGY') || allBadges.has('CITATION_SHIFT')) hints.push('analogical change');
      const hintSuffix = hints.length ? (', ' + hints.join(', ')) : '';
      return '<option value="' + esc(c) + '"' + (c === cid ? ' selected' : '') + '>' + esc(c + ' (' + e.pos + ', ' + cellSpanText + hintSuffix + ')') + '</option>';
    }).join('');

    // Paradigm oracle comparisons for this concept
    const pComps = Object.values((fam.oracle && fam.oracle.records) || {})
      .filter(r => r.concept_id === cid && r.pcomp)
      .map(r => ({ node_id: r.node_id, ...r.pcomp }));

    const pCompHtml = pComps.length
      ? '<div class="grid grid-cols-1 sm:grid-cols-3 gap-2">' + pComps.map(pc => (
          '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)] text-xs space-y-1">' +
          '  <div class="flex items-center justify-between gap-2"><span class="font-mono font-semibold text-[var(--foreground)]">' + esc(pc.node_id) + '</span>' +
          '    <span class="px-1.5 py-0.5 rounded font-medium border ' + (pc.resolves ? 'border-[var(--success)] text-[var(--success)]' : 'border-[var(--border)] text-[var(--muted-foreground)]') + '">' + (pc.resolves ? 'Paradigm Resolves Ambiguity' : 'Unchanged') + '</span></div>' +
          '  <div class="text-[var(--muted-foreground)]">Tied proto-candidates: <span class="font-mono text-[var(--foreground)]">' + esc(pc.cit_fs) + '</span> (citation only) → <span class="font-mono text-[var(--foreground)]">' + esc(pc.par_fs) + '</span> (with paradigm)</div>' +
          '  <div class="text-[var(--muted-foreground)]">Baseline P(truth): <span class="font-mono text-[var(--foreground)]">' + fmtNum(pc.cit_post, 3) + ' → ' + fmtNum(pc.par_post, 3) + '</span></div>' +
          '</div>'
        )).join('') + '</div>'
      : '';

    const isolatingNotice = isIsolatingInvariant
      ? '<div class="bg-[var(--accent)] border border-[var(--border)] rounded-lg px-3 py-2 text-xs text-[var(--foreground)]">This family has an isolating morphology profile (invariant citation forms only — no inflectional affixes).</div>'
      : (isIsolatingGrammaticalized
          ? '<div class="bg-[var(--accent)] border border-[var(--border)] rounded-lg px-3 py-2 text-xs text-[var(--foreground)]">Root began with an isolating morphology profile (1 cell) and grammaticalized inflected paradigm cells along daughter lineages.</div>'
          : '');

    const rowsHtml = nodes.map(n => {
      const nodePar = entry.by_node[n.id];
      if (!nodePar) return '';
      const indentPx = (Number(n.depth) || 0) * 12;
      const rootForms = new Set();
      cellsOrder.forEach(cellId => {
        const cell = nodePar.cells[cellId];
        if (!cell) return;
        const rootSlice = (cell.slices || []).find(s => s.role === 'root');
        if (rootSlice) {
          rootForms.add(cell.tokens.slice(rootSlice.start - 1, rootSlice.end).join(' '));
        }
      });
      const hasAllomorphy = rootForms.size > 1;
      const rowBadges = (nodePar.badges || []).slice();
      if (hasAllomorphy) rowBadges.push('ALLOMORPHY');
      const clsId = nodePar.class_id && nodePar.class_id !== 'default' ? nodePar.class_id : '';
      const clsColorMap = {
        cls_major: 'var(--chart-2)',
        cls_minor: 'var(--chart-3)',
        cls_archaic: 'var(--chart-5)'
      };
      const clsPillHtml = clsId
        ? pillHtml(clsId, clsColorMap[clsId] || 'var(--primary)', 'Inflectional class: ' + clsId)
        : '';

      const numCells = typeof nodePar.num_cells === 'number'
        ? nodePar.num_cells
        : Object.keys(nodePar.cells || {}).length;
      const cellDelta = typeof nodePar.cell_delta === 'number'
        ? nodePar.cell_delta
        : (rootCellsCount !== null ? (numCells - rootCellsCount) : 0);
      let cellCntText = numCells + (numCells === 1 ? ' cell' : ' cells');
      let cellCntCol = 'var(--muted-foreground)';
      if (!n.is_root && cellDelta !== 0) {
        const deltaStr = cellDelta > 0 ? ('+' + cellDelta) : ('−' + Math.abs(cellDelta));
        cellCntText += ' (' + deltaStr + ')';
        cellCntCol = cellDelta > 0 ? 'var(--success)' : 'var(--warning)';
      }
      const cellTipParts = [numCells + ' active paradigm cell' + (numCells === 1 ? '' : 's')];
      if (rootCellsCount !== null && !n.is_root) {
        cellTipParts.push('root ' + rootId + ': ' + rootCellsCount);
      }
      if (nodePar.e_score !== undefined && nodePar.e_score !== null) {
        cellTipParts.push('E=' + fmtNum(nodePar.e_score, 2));
      }
      if (nodePar.i_score !== undefined && nodePar.i_score !== null) {
        cellTipParts.push('I=' + fmtNum(nodePar.i_score, 2));
      }
      const cellCntPillHtml = pillHtml(cellCntText, cellCntCol, cellTipParts.join(' · '));

      const cellTds = cellsOrder.map(cellId => {
        const cell = nodePar.cells[cellId];
        if (!cell) return '<td class="py-2 px-2 text-xs text-[var(--muted-foreground)] whitespace-nowrap">—</td>';
        const isCit = cell.is_citation || cellId === nodePar.citation_cell_id;
        return (
          '<td class="py-2 px-2 align-top whitespace-nowrap ' + (isCit ? 'bg-[var(--accent)]' : '') + '">' +
          '  <div class="text-xs font-mono font-semibold text-[var(--foreground)]">' +
          renderFormSurfaceHtml(cell, n.is_leaf) +
          (isCit ? ' <span class="text-[var(--primary)]" title="Citation cell">★</span>' : '') +
          '  </div>' +
          '  <div class="mt-1">' + renderMorphTokens(cell.tokens, cell.slices, true, cell.stressed_token_index, cell.secondary_stressed_token_indices) + '</div>' +
          '</td>'
        );
      }).join('');

      const leafStressPill = (n.is_leaf && n.stress_transcribed === true)
        ? renderLeafStressTranscribedBadge(true)
        : '';

      return (
        '<tr>' +
        '  <td class="py-2 px-2 text-xs font-mono min-w-[130px] max-w-[200px] sm:max-w-none" style="padding-left:' + (8 + indentPx) + 'px">' +
        '    <div class="whitespace-nowrap ' + (n.is_leaf ? 'font-semibold text-[var(--foreground)]' : 'text-[var(--muted-foreground)]') + '">' + esc(n.id) + '</div>' +
        '    <div class="mt-0.5 flex flex-wrap items-center gap-1">' + clsPillHtml + cellCntPillHtml + leafStressPill + renderBadges(rowBadges) + '</div>' +
        '  </td>' +
        cellTds +
        '</tr>'
      );
    }).join('');

    const famSum = fam.summary || {};
    const famCellSpan = (famSum.paradigm_cell_min !== null && famSum.paradigm_cell_min !== undefined && famSum.paradigm_cell_max !== null && famSum.paradigm_cell_max !== undefined)
      ? (' · Paradigm cells: <strong class="text-[var(--foreground)] font-mono">' + esc(Number(famSum.paradigm_cell_min) === Number(famSum.paradigm_cell_max) ? String(famSum.paradigm_cell_min) : (String(famSum.paradigm_cell_min) + '–' + String(famSum.paradigm_cell_max))) + '</strong>')
      : '';

    return (
      '<div class="space-y-3">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1.5">' +
      '    <div class="flex flex-wrap items-center justify-between gap-2 min-w-0">' +
      '      <div class="flex flex-wrap items-center gap-2 min-w-0 max-w-full">' +
      '        <span class="text-xs font-medium text-[var(--muted-foreground)]">Paradigm Concept</span>' +
      '        <select id="sp-par-concept" aria-label="Select paradigm concept" class="w-full sm:w-auto px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)] max-w-full min-w-0">' + optionsHtml + '</select>' +
      '      </div>' +
      '      <div class="text-xs text-[var(--muted-foreground)]">Morphology: <strong class="text-[var(--foreground)]">' + esc(humanMorphology(par.profile)) + '</strong>' + famCellSpan + ' · ★ = citation cell</div>' +
      '    </div>' +
      '    <p class="text-xs text-[var(--muted-foreground)]">Inflected forms across the phylogeny — showing paradigm cell expansion/syncretism, stem allomorphy (Sturtevant\'s paradox), analogical leveling, and whether oblique forms resolve proto-phoneme ambiguity.</p>' +
      '  </div>' +
      isolatingNotice +
      pCompHtml +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
      '    <div class="sp-table-scroll" role="region" tabindex="0" aria-label="Inflectional paradigms across varieties">' +
      '      <table class="sp-sticky-table sp-has-sticky-col w-full text-left">' +
      '        <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
      '          <th class="py-1.5 px-2 whitespace-nowrap" title="Lineage / Variety, Active Cell Count &amp; Morphological Events">Variety</th>' +
      cellsOrder.map(cidCell => '<th class="py-1.5 px-2 font-mono whitespace-nowrap" title="' + esc(humanCellTooltip(cidCell) + ' (' + cidCell + ')') + '">' + esc(humanCellHeader(cidCell)) + '</th>').join('') +
      '        </tr></thead>' +
      '        <tbody>' + rowsHtml + '</tbody>' +
      '      </table>' +
      '    </div>' +
      '  </div>' +
      '</div>'
    );
  }

  function wireParadigmEvents() {
    const sel = document.getElementById('sp-par-concept');
    if (sel) {
      sel.addEventListener('change', () => {
        state.paradigmConceptId = sel.value;
        renderContent();
      });
    }
  }

  // -------------------------------------------------------------------------
  // TAB 4: 3-Level Reconstructibility Oracle
  // -------------------------------------------------------------------------
  function buildFailureBarSvg(fmc) {
    const entries = Object.entries(fmc || {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
    if (!entries.length) {
      return '<p class="text-xs text-[var(--muted-foreground)]">No ambiguity or failure modes recorded for this slice.</p>';
    }
    const maxV = Math.max(1, ...entries.map(([, v]) => v));
    const W = 580, rowH = 26, padL = 265, padR = 48, padT = 8;
    const H = padT + entries.length * rowH + 8;
    const barW = W - padL - padR;

    const cFg = cssVar('--foreground', '#111');
    const cMuted = cssVar('--muted-foreground', '#666');
    const cSuccess = cssVar('--success', '#15803d');
    const cErr = cssVar('--error', '#b91c1c');
    const cWarn = cssVar('--warning', '#b45309');

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto min-w-[480px]" role="img" aria-label="Reconstructibility failure mode counts">';
    entries.forEach(([mode, cnt], i) => {
      const y = padT + i * rowH;
      const w = Math.max(4, (cnt / maxV) * barW);
      const col = mode.startsWith('identifiable') ? cSuccess : (mode.includes('tie') || mode.includes('ambiguity') ? cWarn : cErr);
      svg += '<text x="' + (padL - 10) + '" y="' + (y + 16) + '" text-anchor="end" font-size="12" fill="' + cFg + '"><title>' + esc(mode) + '</title>' + esc(humanFailureMode(mode)) + '</text>';
      svg += '<rect x="' + padL + '" y="' + (y + 4) + '" width="' + w.toFixed(1) + '" height="16" rx="3" fill="' + col + '" opacity="0.85" />';
      svg += '<text x="' + (padL + w + 6).toFixed(1) + '" y="' + (y + 16) + '" text-anchor="start" font-size="12" font-weight="600" fill="' + cMuted + '">' + esc(cnt) + '</text>';
    });
    svg += '</svg>';
    return svg;
  }

  function renderOracleTab(fam) {
    const ora = fam.oracle || {};
    const regimes = ora.regimes || [];
    const views = ora.views || [];
    const summaries = ora.summaries || [];
    const records = ora.records || {};
    const internalNodes = ora.internal_nodes || [];
    const concepts = fam.concepts || [];

    if (!summaries.length && !Object.keys(records).length) {
      return '<div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 text-xs text-[var(--muted-foreground)]">No Identifiability Oracle data recorded for this family (blind-only bundle without identifiability_oracle.json).</div>';
    }

    const subsets = [];
    summaries.forEach(s => {
      if (s && s.subset && !subsets.includes(s.subset)) subsets.push(s.subset);
    });
    if (subsets.length && !subsets.includes(state.oracleSubset)) {
      state.oracleSubset = subsets[0];
    }

    const summary = summaries.find(
      s => s.regime === state.oracleRegime && s.view === state.oracleView && s.subset === state.oracleSubset
    ) || summaries[0];

    const rvKey = state.oracleRegime + '|' + state.oracleView;

    const metrics = summary ? [
      { label: 'Evaluated', value: String(summary.n), tip: 'Number of ancestral (node × concept) targets evaluated in this slice.' },
      { label: 'Root Cognate ID (L0)', value: pct(summary.l0), tip: 'Level 0: share of ancestral concepts whose true proto-etymon is identifiable.' },
      { label: 'Uniquely Identifiable (L1)', value: pct(summary.l1_ex), tip: 'Level I: share of proto-forms with a unique phonological inverse (1 candidate).' },
      { label: 'Tie Upper Bound (L1)', value: pct(summary.l1_tub), tip: 'Level I information-theoretic upper bound on exact accuracy under irreducible ties.' },
      { label: 'CTMC Baseline (L2)', value: pct(summary.l2_l_ex) + ' (NED ' + fmtNum(summary.l2_l_ned, 2) + ')', tip: 'Level II leave-one-out statistical CTMC reference reconstructor exact match and edit distance.' },
      { label: 'Parsimony Baseline (L2)', value: pct(summary.l2_s_ex) + ' (NED ' + fmtNum(summary.l2_s_ned, 2) + ')', tip: 'Level II Sankoff maximum-parsimony baseline exact match and normalized edit distance.' },
      { label: 'Hoenigswald / Naturalness', value: fmtNum(summary.hoen, 2) + ' / ' + fmtNum(summary.nat, 2), tip: 'Regularity (split-free Hoenigswald score) and typological directional naturalness.' }
    ] : [];

    const metricsHtml = metrics.map(m => (
      '<div title="' + esc(m.tip) + '" class="bg-[var(--content)] border border-[var(--card-border)] rounded px-2.5 py-2">' +
      '  <div class="text-xs text-[var(--muted-foreground)]">' + esc(m.label) + '</div>' +
      '  <div class="text-xs font-mono font-semibold text-[var(--foreground)] mt-0.5">' + esc(m.value) + '</div>' +
      '</div>'
    )).join('');

    // Interactive (Node × Concept) Matrix
    const matrixRows = concepts.map(c => {
      const cells = internalNodes.map(nid => {
        const key = nid + '|' + c.id;
        const rec = records[key];
        const cell = rec && rec.rv && rec.rv[rvKey];
        if (!cell) return '<td class="p-1 text-center text-xs text-[var(--muted-foreground)]">—</td>';
        const isSel = state.oracleSelectedKey === key;
        const isVal = cell.v === 'validated_target';
        const isUnd = cell.v === 'underdetermined';
        const colVar = isVal ? 'var(--success)' : (isUnd ? 'var(--error)' : 'var(--warning)');
        const ring = isSel ? 'ring-2 ring-[var(--primary)] font-bold' : '';
        return (
          '<td class="p-1 text-center">' +
          '  <button type="button" data-ora-key="' + esc(key) + '" aria-pressed="' + (isSel ? 'true' : 'false') + '" ' +
          '    title="' + esc('Click to inspect ' + nid + ' × ' + c.id + ': ' + humanValidityLabel(cell.v) + ' (' + cell.fs + ' candidate(s))') + '" ' +
          '    class="sp-ora-cell-btn w-full min-w-[44px] px-1.5 py-1 rounded text-xs font-mono font-semibold border ' + ring + '" ' +
          '    style="border-color:' + colVar + ';color:' + colVar + ';">' +
          (isVal ? '✓' : (isUnd ? '×' : '~')) + ' F' + esc(cell.fs) +
          '  </button>' +
          '</td>'
        );
      }).join('');
      return '<tr><td class="py-1 px-2 text-xs font-mono text-[var(--foreground)] whitespace-nowrap">' + esc(c.id) + '</td>' + cells + '</tr>';
    }).join('');

    // Selected cell deep-dive
    const selRec = records[state.oracleSelectedKey];
    const selCell = selRec && selRec.rv && selRec.rv[rvKey];
    let detailHtml = '<p class="text-xs text-[var(--muted-foreground)]">Click any cell in the matrix to inspect per-position candidates, competing proto-forms, and baseline reconstructions.</p>';
    if (selRec && selCell) {
      const protoForms = (fam.forms && fam.forms[selRec.concept_id] && fam.forms[selRec.concept_id][selRec.node_id]) || [];
      const pf0 = protoForms.length ? protoForms[0] : null;
      const pf0SecSet = new Set(
        (pf0 && Array.isArray(pf0.secondary_stressed_token_indices))
          ? pf0.secondary_stressed_token_indices.map(Number)
          : []
      );
      const trueFormStr = pf0
        ? (pf0.tokens || []).map((tok, ti) => {
            const tStr = String(tok || '');
            if (pf0.stressed_token_index !== null && pf0.stressed_token_index !== undefined && ti === Number(pf0.stressed_token_index) && !tStr.startsWith('ˈ')) {
              return 'ˈ' + tStr.replace(/^ˌ/, '');
            }
            if (pf0SecSet.has(ti) && !tStr.startsWith('ˌ') && !tStr.startsWith('ˈ')) {
              return 'ˌ' + tStr;
            }
            return tStr;
          }).join(' ')
        : '—';
      const isVal = selCell.v === 'validated_target';
      const vCol = isVal ? 'var(--success)' : (selCell.v === 'underdetermined' ? 'var(--error)' : 'var(--warning)');

      const altsHtml = (selCell.ta && selCell.ta.length)
        ? selCell.ta.map(a => '<span class="inline-block px-2 py-0.5 rounded text-xs font-mono border border-[var(--error)] text-[var(--error)]">*' + escHtmlWithTones(a) + '</span>').join(' ')
        : '<span class="text-xs text-[var(--muted-foreground)]">None — uniquely determined under the true sound-law cascade.</span>';

      const slotsRows = (selCell.slots || []).map(sl => (
        '<tr class="border-b border-[var(--card-border)] text-xs font-mono">' +
        '  <td class="py-1 px-2">#' + esc(sl[0]) + '</td>' +
        '  <td class="py-1 px-2 font-semibold text-[var(--foreground)]">' + escHtmlWithTones(sl[1]) + '</td>' +
        '  <td class="py-1 px-2">' + esc(sl[2]) + '</td>' +
        '  <td class="py-1 px-2 font-sans text-[var(--muted-foreground)]" title="' + esc(sl[3]) + '">' + esc(humanFailureMode(sl[3])) + '</td>' +
        '  <td class="py-1 px-2">' + escHtmlWithTones((sl[4] || []).join(', ')) + (Number(sl[2]) > (sl[4] || []).length ? ' …' : '') + '</td>' +
        '</tr>'
      )).join('');

      const pcompBlock = selRec.pcomp
        ? '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)] text-xs space-y-1">' +
          '  <div class="font-semibold text-[var(--foreground)]">Citation-Only vs. Full-Paradigm Reconstructibility</div>' +
          '  <div class="text-[var(--muted-foreground)]">Tied candidates: <span class="font-mono text-[var(--foreground)]">' + esc(selRec.pcomp.cit_fs) + '</span> (citation only) → <span class="font-mono text-[var(--foreground)]">' + esc(selRec.pcomp.par_fs) + '</span> (with paradigm)</div>' +
          '  <div class="text-[var(--muted-foreground)]">Baseline P(truth): <span class="font-mono text-[var(--foreground)]">' + fmtNum(selRec.pcomp.cit_post, 3) + ' → ' + fmtNum(selRec.pcomp.par_post, 3) + '</span> · ' + (selRec.pcomp.resolves ? '<span class="text-[var(--success)] font-medium">Paradigm Resolves Ambiguity</span>' : 'Unchanged') + '</div>' +
          '</div>'
        : '';

      const l0 = selRec.l0 || {};
      const validityCodeTitle = esc(String(selCell.v || 'unknown').toUpperCase());
      detailHtml =
        '<div class="space-y-2.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
        '    <div><span class="text-sm font-mono font-bold text-[var(--foreground)]">' + esc(selRec.node_id + ' × ' + selRec.concept_id) + '</span>' +
        '      <span class="ml-2 text-xs font-mono text-[var(--muted-foreground)]">True proto-form: *' + escHtmlWithTones(trueFormStr) + '</span></div>' +
        '    <span title="' + validityCodeTitle + '" class="px-2 py-0.5 rounded text-xs font-medium border" style="border-color:' + vCol + ';color:' + vCol + ';">' + esc(humanValidityLabel(selCell.v)) + ' (' + esc(selCell.fs) + ' candidate' + (Number(selCell.fs) === 1 ? '' : 's') + ')</span>' +
        '  </div>' +
        (selCell.note ? '<div class="text-xs text-[var(--muted-foreground)]">' + escHtmlWithTones(selCell.note) + '</div>' : '') +
        '  <div class="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">' +
        '    <div class="p-2 rounded border border-[var(--card-border)] bg-[var(--content)] space-y-0.5">' +
        '      <div class="font-semibold text-[var(--foreground)]">Level 0 — Root Cognate Identifiability</div>' +
        '      <div class="text-[var(--muted-foreground)]">Etymon identifiable: <span class="font-mono text-[var(--foreground)]">' + (l0.id ? 'Yes' : 'No') + '</span> · Competing roots: <span class="font-mono text-[var(--foreground)]">' + esc(l0.comp) + '</span></div>' +
        '      <div class="text-[var(--muted-foreground)]">Cognate daughters: <span class="font-mono text-[var(--foreground)]">' + pct(l0.frac) + '</span> · Parallel shift: <span class="font-mono text-[var(--foreground)]">' + (l0.hom ? 'Yes' : 'No') + '</span></div>' +
        '    </div>' +
        '    <div class="p-2 rounded border border-[var(--card-border)] bg-[var(--content)] space-y-0.5">' +
        '      <div class="font-semibold text-[var(--foreground)]">Level II — Automated Baseline Reconstructors</div>' +
        '      <div class="font-mono text-[var(--muted-foreground)]">CTMC: <span class="text-[var(--foreground)]">*' + escHtmlWithTones(selCell.l_tok || '—') + '</span> (P=' + fmtNum(selCell.l_post, 3) + ', NED=' + fmtNum(selCell.l_ned, 2) + ')</div>' +
        '      <div class="font-mono text-[var(--muted-foreground)]">Parsimony: <span class="text-[var(--foreground)]">*' + escHtmlWithTones(selCell.s_tok || '—') + '</span> (NED=' + fmtNum(selCell.s_ned, 2) + ')</div>' +
        '      <div class="font-mono text-[var(--muted-foreground)]">Hoenigswald=' + fmtNum(selCell.hoen, 3) + ' · Naturalness=' + fmtNum(selCell.nat, 3) + '</div>' +
        '    </div>' +
        '  </div>' +
        '  <div><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Competing Proto-Form Candidates</div><div class="flex flex-wrap gap-1.5">' + altsHtml + '</div></div>' +
        pcompBlock +
        '  <div class="sp-table-scroll" role="region" tabindex="0" aria-label="Per-position proto-phoneme candidates">' +
        '    <table class="sp-sticky-table w-full text-left">' +
        '      <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '        <th class="py-1 px-2">Pos.</th><th class="py-1 px-2">True</th><th class="py-1 px-2">Tied</th><th class="py-1 px-2">Reason</th><th class="py-1 px-2">Candidate Phonemes</th>' +
        '      </tr></thead>' +
        '      <tbody>' + slotsRows + '</tbody>' +
        '    </table>' +
        '  </div>' +
        '</div>';
    }

    return (
      '<div class="space-y-3">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">' +
      '    <p class="text-xs text-[var(--muted-foreground)]">Checks whether each proto-form is mathematically recoverable from daughter forms alone — separating genuine reconstruction errors from inherent historical ambiguity.</p>' +
      '    <div class="flex flex-wrap items-center gap-3 min-w-0">' +
      '      <label class="text-xs text-[var(--muted-foreground)] flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-1.5 w-full sm:w-auto min-w-0">Evidence Regime' +
      '        <select id="sp-ora-regime" class="w-full sm:w-auto max-w-full min-w-0 px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs text-[var(--foreground)]">' +
      regimes.map(r => '<option value="' + esc(r) + '"' + (r === state.oracleRegime ? ' selected' : '') + '>' + esc(humanOracleRegime(r)) + '</option>').join('') +
      '        </select></label>' +
      '      <label class="text-xs text-[var(--muted-foreground)] flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-1.5 w-full sm:w-auto min-w-0">Transcription View' +
      '        <select id="sp-ora-view" class="w-full sm:w-auto max-w-full min-w-0 px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs text-[var(--foreground)]">' +
      views.map(v => '<option value="' + esc(v) + '"' + (v === state.oracleView ? ' selected' : '') + '>' + esc(humanOracleView(v)) + '</option>').join('') +
      '        </select></label>' +
      '      <label class="text-xs text-[var(--muted-foreground)] flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-1.5 w-full sm:w-auto min-w-0">Concept Subset' +
      '        <select id="sp-ora-subset" class="w-full sm:w-auto max-w-full min-w-0 px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs text-[var(--foreground)]">' +
      subsets.map(sub => '<option value="' + esc(sub) + '"' + (sub === state.oracleSubset ? ' selected' : '') + '>' + esc(humanOracleSubset(sub)) + '</option>').join('') +
      '        </select></label>' +
      '    </div>' +
      '    <div class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2">' + metricsHtml + '</div>' +
      '  </div>' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
      '    <h2 class="text-sm font-semibold text-[var(--foreground)] pb-1">Sources of Reconstruction Ambiguity</h2>' +
      '    <div class="overflow-x-auto" role="region" tabindex="0" aria-label="Sources of reconstruction ambiguity">' + buildFailureBarSvg(summary && summary.fmc) + '</div>' +
      '  </div>' +
      '  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
      '    <div id="sp-oracle-matrix" class="lg:col-span-6 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0 space-y-2">' +
      '      <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Proto-Node × Concept Reconstructibility Matrix</h2>' +
      '        <span class="sp-hint-pill">Click any cell to inspect →</span>' +
      '      </div>' +
      '      <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[var(--muted-foreground)]">' +
      '        <span><strong style="color:var(--success)">✓</strong> Unique (1 proto-form)</span>' +
      '        <span><strong style="color:var(--warning)">~</strong> Identifiable up to relabeling</span>' +
      '        <span><strong style="color:var(--error)">×</strong> Ambiguous (N tied candidates)</span>' +
      '      </div>' +
      '      <div class="sp-table-scroll" role="region" tabindex="0" aria-label="Proto-Node by Concept Reconstructibility Matrix">' +
      '        <table class="sp-sticky-table sp-has-sticky-col w-full text-left">' +
      '          <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
      '            <th class="py-1.5 px-2 whitespace-nowrap">Concept</th>' +
      internalNodes.map(nid => '<th class="py-1.5 px-1 text-center font-mono whitespace-nowrap">' + esc(nid) + '</th>').join('') +
      '          </tr></thead>' +
      '          <tbody>' + matrixRows + '</tbody>' +
      '        </table>' +
      '      </div>' +
      '    </div>' +
      '    <div id="sp-oracle-detail" class="lg:col-span-6 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
      '      <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Proto-Form Reconstructibility Inspector</h2>' +
      '        <button type="button" id="sp-back-to-matrix-btn" class="lg:hidden px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--foreground)]"><span aria-hidden="true">↑</span> Back to Matrix</button>' +
      '      </div>' +
      '      <div class="pt-2">' + detailHtml + '</div>' +
      '    </div>' +
      '  </div>' +
      '</div>'
    );
  }

  function wireOracleEvents() {
    const regEl = document.getElementById('sp-ora-regime');
    if (regEl) regEl.addEventListener('change', () => { state.oracleRegime = regEl.value; renderContent(); });
    const vwEl = document.getElementById('sp-ora-view');
    if (vwEl) vwEl.addEventListener('change', () => { state.oracleView = vwEl.value; renderContent(); });
    const subEl = document.getElementById('sp-ora-subset');
    if (subEl) subEl.addEventListener('change', () => { state.oracleSubset = subEl.value; renderContent(); });
    document.querySelectorAll('[data-ora-key]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.oracleSelectedKey = btn.getAttribute('data-ora-key');
        renderContent();
        if (isNarrowViewport()) smoothScrollToId('sp-oracle-detail');
      });
    });
    const backBtn = document.getElementById('sp-back-to-matrix-btn');
    if (backBtn) {
      backBtn.addEventListener('click', () => smoothScrollToId('sp-oracle-matrix'));
    }
  }

  __RECON_TAB_PLACEHOLDER__
  function renderContent() {
    const fam = curFam();
    const content = document.getElementById('sp-content');
    if (!fam || !content) return;
    if (typeof content.setAttribute === 'function') {
      content.setAttribute('aria-labelledby', 'sp-tab-' + state.tab);
    }
    if (state.tab === 'phylo') {
      content.innerHTML = renderPhyloTab(fam);
      wirePhyloEvents(fam);
    } else if (state.tab === 'concept') {
      content.innerHTML = renderConceptTab(fam);
      wireConceptEvents();
    } else if (state.tab === 'paradigm') {
      content.innerHTML = renderParadigmTab(fam);
      wireParadigmEvents();
    } else if (state.tab === 'oracle') {
      content.innerHTML = renderOracleTab(fam);
      wireOracleEvents();
    } else if (state.tab === 'recon') {
      content.innerHTML = renderReconstructionTab(fam);
      wireReconstructionEvents(fam);
    }
  }

  function renderAll() {
    renderHeader();
    renderContent();
  }

  window.addEventListener('themechange', renderAll);

  async function boot() {
    try {
      const payload = await decodeInitialPayload();
      state.families = Array.isArray(payload.families) ? payload.families : [];
      if (state.families.length) {
        initFamilyDefaults(state.families[0]);
      }
      renderAll();
    } catch (err) {
      const content = document.getElementById('sp-content');
      if (content) {
        content.innerHTML = '<div class="p-4 rounded border border-[var(--error)] text-xs text-[var(--error)]">Failed to initialize SynthPhylo Inspector: ' + esc(err && err.message ? err.message : String(err)) + '</div>';
      }
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
""".replace("  __RECON_TAB_PLACEHOLDER__", _RECON_TAB_JS)


def render_family_inspector_html(
    payload: Mapping[str, Any],
    *,
    title: str = "SynthPhylo Language Family Inspector",
    antigravity_ui: bool = False,
    walkthrough_href: str | None = None,
) -> str:
    """Render a self-contained interactive HTML explorer for one or more SynthPhylo families.

    Parameters
    ----------
    payload:
        Output of :func:`extract_multi_family_payload` or :func:`extract_family_view_payload`.
    title:
        Document title displayed in the header and ``<title>``.
    antigravity_ui:
        When ``True``, omits standalone browser CSS-variable fallback injection so the
        artifact relies 100% on Antigravity's injected semantic tokens (with zero ``:root``
        blocks and zero ``var(--vscode-*)`` / ``var(--app-*)`` references in both modes).
    walkthrough_href:
        Optional URL back to the unified Part I & Part II Visual Walkthrough hub.
    """
    normalized = _normalize_payload(payload)
    embedded_data_tag = _serialize_embedded_payload(normalized)
    safe_title = html.escape(title, quote=True)
    fallback_tag = "" if antigravity_ui else f"<script>{_STANDALONE_THEME_FALLBACK_JS}</script>"
    walkthrough_banner = ""
    if walkthrough_href:
        safe_wt = html.escape(walkthrough_href, quote=True)
        walkthrough_banner = (
            '    <nav aria-label="Walkthrough navigation" class="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 rounded-lg bg-[var(--card)] border border-[var(--border)] text-xs">\n'
            '      <div class="sp-site-nav-group">\n'
            f'        <a href="{safe_wt}" class="sp-site-nav-btn" title="Open the Part I (LLM Harness) and Part II (SynthPhylo Pipeline) visual walkthrough">'
            '<span aria-hidden="true">←</span> Visual Walkthrough <span class="hidden sm:inline">(Part I &amp; II)</span>'
            "</a>\n"
            '        <span aria-current="page" class="sp-site-nav-active">Live 8-Family Inspector</span>\n'
            "      </div>\n"
            '      <span class="text-[var(--muted-foreground)] hidden lg:inline">Inspect forward-simulated trees, sound laws, paradigms &amp; identifiability bounds</span>\n'
            "    </nav>\n"
        )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />\n'
        '  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 32 32%27%3E%3Crect width=%2732%27 height=%2732%27 rx=%278%27 fill=%27%231d4ed8%27/%3E%3Cpath d=%27M8 16h6v-6h10M14 16v6h10%27 fill=%27none%27 stroke=%27%23fff%27 stroke-width=%273%27 stroke-linecap=%27round%27/%3E%3C/svg%3E" />\n'
        f"  <title>{safe_title}</title>\n"
        f'  <script src="{TAILWIND_SCRIPT_URL}"></script>\n'
        f"  {_RESPONSIVE_CSS}\n"
        f"  {fallback_tag}\n"
        "</head>\n"
        '<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">\n'
        '  <div id="sp-shell" class="w-full max-w-[1920px] mx-auto px-4 xl:px-6 py-3 space-y-3 min-w-0">\n'
        f"{walkthrough_banner}"
        '    <header id="sp-header" class="space-y-1"></header>\n'
        '    <main id="sp-content" role="tabpanel" aria-labelledby="sp-tab-phylo" class="min-w-0">\n'
        '      <div class="p-4 text-xs text-[var(--muted-foreground)]">Loading SynthPhylo Language Family Inspector…</div>\n'
        "    </main>\n"
        "  </div>\n"
        f"  {embedded_data_tag}\n"
        f"  <script>{_APP_SCRIPT_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def write_family_inspector(
    bundle_dirs: Sequence[Path | str],
    output_path: Path | str,
    *,
    title: str = "SynthPhylo Language Family Inspector",
    antigravity_ui: bool = False,
    export_json_path: Path | str | None = None,
    walkthrough_href: str | None = None,
    submissions: Sequence[Path | str | tuple[str, Path | str]] | None = None,
) -> Path:
    """Extract one or more bundles and write the interactive HTML explorer (and optional JSON)."""
    payload = extract_multi_family_payload(bundle_dirs, submissions=submissions)
    html_str = render_family_inspector_html(
        payload,
        title=title,
        antigravity_ui=antigravity_ui,
        walkthrough_href=walkthrough_href,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_str, encoding="utf-8")

    if export_json_path is not None:
        json_out = Path(export_json_path)
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return out


__all__ = [
    "TAILWIND_SCRIPT_URL",
    "render_family_inspector_html",
    "write_family_inspector",
]
