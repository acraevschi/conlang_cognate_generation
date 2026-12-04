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
  const computed = getComputedStyle(root);
  if (computed.getPropertyValue('--background').trim() !== '') return;
  const dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  const tokens = dark ? {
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
  } : {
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
  for (const [k, v] of Object.entries(tokens)) {
    root.style.setProperty(k, v);
  }
})();
"""


_APP_SCRIPT_JS = r"""
(function () {
  'use strict';

  const state = {
    families: [],
    familyIdx: 0,
    tab: 'phylo',
    selectedNodeId: null,
    selectedBranchId: null,
    showLoanArcs: true,
    timeKy: 0,
    playing: false,
    playTimer: null,
    // Tab 2
    conceptSearch: '',
    conceptFilter: 'all',
    selectedConceptId: null,
    showGroundTruth: false,
    traceTargetNodeId: null,
    // Tab 3
    paradigmConceptId: null,
    // Tab 4
    oracleRegime: 'blind_observed__with_outgroups',
    oracleView: 'raw_tokens',
    oracleSubset: 'all_concepts',
    oracleSelectedKey: null,
    // Mobile control drawer
    mobileFiltersOpen: false
  };

  function esc(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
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

  function stopPlayback() {
    state.playing = false;
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
  }

  function initFamilyDefaults(fam) {
    stopPlayback();
    if (!fam) return;
    const nodes = fam.tree.nodes || [];
    const branches = fam.tree.branches || [];
    state.selectedNodeId = fam.tree.root_id || (nodes[0] && nodes[0].id) || null;
    state.selectedBranchId = branches.length ? branches[0].id : null;
    state.timeKy = Number(fam.tree.root_depth_ky || 0);

    const concepts = fam.concepts || [];
    // Prefer an interesting default concept (e.g. CONCEPT_009 or first with loan/compound/paradigm)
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
    // Prefer an underdetermined cell if available so users see tie alternatives right away
    const rvKey = state.oracleRegime + '|' + state.oracleView;
    const underKey = recKeys.find(k => {
      const r = fam.oracle.records[k];
      return r && r.rv && r.rv[rvKey] && r.rv[rvKey].v === 'underdetermined';
    });
    if (underKey) state.oracleSelectedKey = underKey;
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

  function badgeColorClass(badge) {
    switch (badge) {
      case 'LOAN': return 'border-[var(--chart-4)] text-[var(--chart-4)]';
      case 'SEM_SHIFT': return 'border-[var(--warning)] text-[var(--warning)]';
      case 'COMPOUND':
      case 'FUSION': return 'border-[var(--chart-2)] text-[var(--chart-2)]';
      case 'ANALOGY':
      case 'CITATION_SHIFT': return 'border-[var(--chart-3)] text-[var(--chart-3)]';
      case 'NOISE': return 'border-[var(--error)] text-[var(--error)]';
      default: return 'border-[var(--border)] text-[var(--muted-foreground)]';
    }
  }

  function renderMorphTokens(tokens, slices) {
    const roleByIdx = {};
    (slices || []).forEach(sl => {
      for (let i = sl.start; i <= sl.end; i++) roleByIdx[i] = sl.role || 'root';
    });
    return (tokens || []).map((tok, idx) => {
      const oneIdx = idx + 1;
      if (tok === '+' || tok === '-') {
        return '<span class="inline-block px-1 mx-0.5 text-xs font-mono font-bold text-[var(--muted-foreground)]">' + esc(tok) + '</span>';
      }
      const role = roleByIdx[oneIdx] || 'root';
      const col = roleColorVar(role);
      const toneStyle = isChaoTone(tok)
        ? 'font-semibold underline decoration-dotted'
        : 'font-medium';
      return (
        '<span title="' + esc(role + ' (#' + oneIdx + ')') + '" ' +
        'class="inline-block px-1.5 py-0.5 mr-0.5 mb-0.5 rounded text-xs font-mono border ' + toneStyle + '" ' +
        'style="border-color:' + col + ';color:' + col + ';">' + esc(tok) + '</span>'
      );
    }).join('');
  }

  function renderBadges(badges) {
    if (!badges || !badges.length) return '';
    return badges.map(b =>
      '<span class="inline-block px-1.5 py-0.5 rounded text-xs font-mono border ' + badgeColorClass(b) + '">' + esc(b) + '</span>'
    ).join(' ');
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

  // -------------------------------------------------------------------------
  // Header + Family Switcher + KPI Bar + Tabs
  // -------------------------------------------------------------------------
  function renderHeader() {
    const fam = curFam();
    const el = document.getElementById('sp-header');
    if (!fam || !el) return;
    const s = fam.summary || {};

    const switcherButtons = state.families.map((f, idx) => {
      const active = idx === state.familyIdx;
      const cls = active
        ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]'
        : 'bg-[var(--card)] text-[var(--foreground)] border-[var(--border)] hover:bg-[var(--accent)]';
      return (
        '<button type="button" data-fam-idx="' + idx + '" ' +
        'class="shrink-0 px-3 py-1.5 rounded-md border text-xs font-medium transition-colors ' + cls + '">' +
        '<span>' + esc(f.family_id) + '</span>' +
        '<span class="ml-1.5 opacity-80 font-mono">(' + esc(f.preset) + ')</span>' +
        '</button>'
      );
    }).join('');

    const kpis = [
      { label: 'Leaves', value: s.num_leaves },
      { label: 'Concepts', value: s.num_concepts },
      { label: 'Root Depth', value: fmtNum(s.root_depth_ky, 2) + ' ky' },
      { label: 'Morphology', value: s.morphology_profile || '—' },
      { label: 'Loans', value: pct(s.loan_fraction) + ' (' + (s.loan_count || 0) + ')' },
      { label: 'Tonal', value: s.is_tonal ? ('Yes (' + (s.tonal_node_count || 0) + ' nodes)') : 'No' },
      { label: 'Validated Target', value: pct(s.validated_target_rate) }
    ];

    const kpiHtml = kpis.map(k => (
      '<div class="bg-[var(--card)] border border-[var(--card-border)] rounded-md px-3 py-2 min-w-0">' +
      '<div class="text-xs text-[var(--muted-foreground)] truncate">' + esc(k.label) + '</div>' +
      '<div class="text-sm font-semibold font-mono tabular-nums text-[var(--foreground)] truncate mt-0.5">' + esc(k.value) + '</div>' +
      '</div>'
    )).join('');

    const tabs = [
      { id: 'phylo', label: '1. Phylogeny & 2D Geography' },
      { id: 'concept', label: '2. Concept & Derivation Trace' },
      { id: 'paradigm', label: '3. Inflectional Paradigms' },
      { id: 'oracle', label: '4. Identifiability Oracle' }
    ];

    const tabHtml = tabs.map(t => {
      const active = state.tab === t.id;
      const cls = active
        ? 'border-b-2 border-[var(--primary)] text-[var(--primary)] font-semibold'
        : 'border-b-2 border-transparent text-[var(--muted-foreground)] hover:text-[var(--foreground)]';
      return (
        '<button type="button" data-tab="' + t.id + '" ' +
        'class="shrink-0 px-3 py-2 text-xs transition-colors ' + cls + '">' + esc(t.label) + '</button>'
      );
    }).join('');

    el.innerHTML =
      '<div class="flex flex-wrap items-center justify-between gap-2 pb-2">' +
      '  <div class="min-w-0">' +
      '    <h1 class="text-base font-semibold text-[var(--foreground)] truncate">' + esc(document.title) + '</h1>' +
      '    <p class="text-xs text-[var(--muted-foreground)] font-mono">family=' + esc(fam.family_id) +
      ' · seed=' + esc(fam.seed) + ' · rules=' + esc(s.num_rules) + ' · events=' + esc(s.num_events) + '</p>' +
      '  </div>' +
      '  <label class="shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-[var(--border)] bg-[var(--card)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--foreground)] cursor-pointer">' +
      '    <span>Load JSON</span>' +
      '    <input id="sp-file-input" type="file" accept=".json,application/json" class="hidden" />' +
      '  </label>' +
      '</div>' +
      '<div class="flex items-center gap-2 overflow-x-auto whitespace-nowrap pb-2">' + switcherButtons + '</div>' +
      '<div class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2 pb-2">' + kpiHtml + '</div>' +
      '<div class="flex items-center gap-1 overflow-x-auto whitespace-nowrap border-b border-[var(--border)]">' + tabHtml + '</div>';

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

    el.querySelectorAll('[data-tab]').forEach(btn => {
      btn.addEventListener('click', () => {
        stopPlayback();
        state.tab = btn.getAttribute('data-tab');
        renderAll();
      });
    });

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
  // TAB 1: Phylogeny × 2D Geography & Chronological Cascades
  // -------------------------------------------------------------------------
  function buildCladogramSvg(fam) {
    const nodes = fam.tree.nodes || [];
    const branches = fam.tree.branches || [];
    const leaves = nodes.filter(n => n.is_leaf);
    const nLeaves = Math.max(2, leaves.length);
    const maxT = Math.max(0.1, Number(fam.tree.root_depth_ky || 1));

    const W = 580;
    const rowH = Math.max(26, Math.min(38, Math.floor(340 / nLeaves)));
    const rootNode = nodes.find(n => n.is_root) || nodes.find(n => n.id === fam.tree.root_id);
    const rootNodeLabel = rootNode ? String(rootNode.id || '') : '';
    const padL = Math.min(180, Math.max(44, Math.ceil(rootNodeLabel.length * 7.5 + 18)));
    const padR = 72, padT = 24, padB = 34;
    const plotW = W - padL - padR;
    const plotH = Math.max(120, (nLeaves - 1) * rowH);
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

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto min-w-[580px] select-none" role="img" aria-label="Time-calibrated cladogram">';

    // Time grid & axis ticks
    const nTicks = 5;
    for (let i = 0; i <= nTicks; i++) {
      const tVal = (maxT * i) / nTicks;
      const x = xOf(tVal).toFixed(1);
      svg += '<line x1="' + x + '" y1="' + (padT - 6) + '" x2="' + x + '" y2="' + (padT + plotH + 6) + '" stroke="' + cBorder + '" stroke-width="1" stroke-dasharray="3 3" opacity="0.6" />';
      svg += '<text x="' + x + '" y="' + (H - 10) + '" text-anchor="middle" font-size="12" fill="' + cMuted + '">' + tVal.toFixed(1) + ' ky</text>';
    }

    // Active time scrubber line
    const scrubX = xOf(Math.min(maxT, Math.max(0, state.timeKy))).toFixed(1);
    svg += '<line x1="' + scrubX + '" y1="' + (padT - 10) + '" x2="' + scrubX + '" y2="' + (padT + plotH + 8) + '" stroke="' + cPrimary + '" stroke-width="1.5" stroke-dasharray="4 2" opacity="0.85" />';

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
      const stroke = selected ? cPrimary : (b.island_jump ? cWarn : cChart1);
      const d = 'M ' + x1.toFixed(1) + ' ' + y1.toFixed(1) + ' L ' + x1.toFixed(1) + ' ' + y2.toFixed(1) + ' L ' + x2.toFixed(1) + ' ' + y2.toFixed(1);

      svg += '<path d="' + d + '" fill="none" stroke="' + stroke + '" stroke-width="' + (selected ? sw + 1.5 : sw).toFixed(1) + '" opacity="' + (selected ? '1' : '0.82') + '" />';
      // Wide invisible hit target for easy clicking
      svg += '<path data-branch-id="' + esc(b.id) + '" d="' + d + '" fill="none" stroke="transparent" stroke-width="12" class="cursor-pointer">' +
        '<title>' + esc(b.id + ' | rules=' + b.rule_count + ' | r_e=' + fmtNum(rate, 2) + (b.island_jump ? ' | ISLAND JUMP' : '')) + '</title></path>';

      if (b.rule_count > 0 && (x2 - x1) > 34) {
        const mx = ((x1 + x2) / 2).toFixed(1);
        const my = (y2 - 5).toFixed(1);
        svg += '<text x="' + mx + '" y="' + my + '" text-anchor="middle" font-size="12" fill="' + (selected ? cPrimary : cMuted) + '" class="pointer-events-none">' + esc(b.rule_count) + 'R</text>';
      }
    });

    // Optional contemporaneous loan arcs
    if (state.showLoanArcs && fam.loans && fam.loans.length) {
      // Find branch active for donor at loan.time_ky
      fam.loans.forEach(ln => {
        const recNode = nodeById[ln.recipient_node_id];
        const donNode = ln.donor_node_id ? nodeById[ln.donor_node_id] : null;
        if (!recNode || !donNode) return;
        const lx = xOf(Math.min(maxT, Math.max(0, ln.time_ky)));
        const yRec = yOf(recNode.y_order);
        const yDon = yOf(donNode.y_order);
        const ctrlX = lx + (yDon < yRec ? 18 : -18);
        const midY = (yRec + yDon) / 2;
        const pathD = 'M ' + lx.toFixed(1) + ' ' + yDon.toFixed(1) + ' Q ' + ctrlX.toFixed(1) + ' ' + midY.toFixed(1) + ' ' + lx.toFixed(1) + ' ' + yRec.toFixed(1);
        svg += '<path d="' + pathD + '" fill="none" stroke="' + cLoan + '" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.85">' +
          '<title>' + esc('Loan ' + ln.donor_node_id + ' -> ' + ln.recipient_node_id + ' @ ' + fmtNum(ln.time_ky, 2) + ' ky (' + (ln.concepts || []).join(', ') + ')') + '</title></path>';
        svg += '<circle cx="' + lx.toFixed(1) + '" cy="' + yRec.toFixed(1) + '" r="3.5" fill="' + cLoan + '" />';
      });
    }

    // Nodes
    nodes.forEach(n => {
      const cx = xOf(n.t_end_ky);
      const cy = yOf(n.y_order);
      const selected = state.selectedNodeId === n.id;
      const isJump = n.geo && n.geo.island_jump;
      const r = selected ? 6.5 : (n.is_leaf ? 4.5 : 5);
      const fill = selected ? cPrimary : (isJump ? cWarn : (n.is_leaf ? cChart1 : cCard));
      const stroke = selected ? cFg : (isJump ? cWarn : cChart1);

      svg += '<circle data-node-id="' + esc(n.id) + '" cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="' + r + '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="2" class="cursor-pointer">' +
        '<title>' + esc(n.id + ' (t=' + fmtNum(n.t_end_ky, 2) + ' ky, |Σ|=' + (n.inventory || []).length + ')') + '</title></circle>';

      if (n.is_leaf) {
        const toneMark = (n.tones && Object.keys(n.tones).length) ? ' ♪' : '';
        svg += '<text data-node-id="' + esc(n.id) + '" x="' + (cx + 9).toFixed(1) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="start" font-size="12" font-weight="' + (selected ? '700' : '500') + '" fill="' + (selected ? cPrimary : cFg) + '" class="cursor-pointer">' + esc(n.id + toneMark) + '</text>';
      } else {
        svg += '<text data-node-id="' + esc(n.id) + '" x="' + (cx - 8).toFixed(1) + '" y="' + (cy - 7).toFixed(1) + '" text-anchor="end" font-size="12" font-weight="' + (selected ? '700' : '500') + '" fill="' + (selected ? cPrimary : cMuted) + '" class="cursor-pointer">' + esc(n.id) + '</text>';
      }
    });

    svg += '</svg>';
    return svg;
  }

  function buildGeoMapSvg(fam) {
    const nodes = fam.tree.nodes || [];
    const branches = fam.tree.branches || [];
    const nodeById = {};
    nodes.forEach(n => { nodeById[n.id] = n; });

    const radius = Number((fam.geography_domain && fam.geography_domain.radius) || 10.0);
    const tNow = Number(state.timeKy || 0);
    const W = 340, H = 310;
    const cx0 = W / 2, cy0 = H / 2 - 4;
    const scale = (Math.min(W, H) * 0.41) / radius;

    const sx = x => cx0 + x * scale;
    const sy = y => cy0 - y * scale;

    const cFg = cssVar('--foreground', '#111');
    const cMuted = cssVar('--muted-foreground', '#666');
    const cBorder = cssVar('--border', '#ccc');
    const cPrimary = cssVar('--primary', '#1d4ed8');
    const cWarn = cssVar('--warning', '#b45309');
    const cLoan = cssVar('--chart-4', '#7e22ce');
    const cChart2 = cssVar('--chart-2', '#0f766e');

    // Compute active lineages at tNow
    const activeLineages = [];
    if (tNow <= 1e-6) {
      const rNode = nodeById[fam.tree.root_id];
      if (rNode && rNode.geo) {
        activeLineages.push({
          id: rNode.id, branchId: null, x: rNode.geo.x, y: rNode.geo.y,
          isolation: rNode.geo.isolation, jump: false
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
          activeLineages.push({
            id: c.id, branchId: b.id, x, y, isolation: iso, jump: Boolean(b.island_jump)
          });
        }
      });
    }

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto max-w-[360px] mx-auto select-none" role="img" aria-label="2D Ornstein-Uhlenbeck habitat map">';

    // Bounded disk + inner mainland core ring
    svg += '<circle cx="' + cx0 + '" cy="' + cy0 + '" r="' + (radius * scale).toFixed(1) + '" fill="none" stroke="' + cBorder + '" stroke-width="1.5" />';
    svg += '<circle cx="' + cx0 + '" cy="' + cy0 + '" r="' + (radius * 0.62 * scale).toFixed(1) + '" fill="none" stroke="' + cBorder + '" stroke-width="1" stroke-dasharray="4 4" opacity="0.7" />';
    svg += '<line x1="' + (cx0 - radius * scale).toFixed(1) + '" y1="' + cy0 + '" x2="' + (cx0 + radius * scale).toFixed(1) + '" y2="' + cy0 + '" stroke="' + cBorder + '" stroke-width="1" opacity="0.35" />';
    svg += '<line x1="' + cx0 + '" y1="' + (cy0 - radius * scale).toFixed(1) + '" x2="' + cx0 + '" y2="' + (cy0 + radius * scale).toFixed(1) + '" stroke="' + cBorder + '" stroke-width="1" opacity="0.35" />';
    svg += '<text x="' + (cx0 + radius * scale - 4).toFixed(1) + '" y="' + (cy0 - radius * scale + 14).toFixed(1) + '" text-anchor="end" font-size="12" fill="' + cMuted + '">R=' + radius.toFixed(0) + '</text>';

    // Migration trails up to tNow
    branches.forEach(b => {
      const p = nodeById[b.parent_id];
      const c = nodeById[b.child_id];
      if (!p || !c || !p.geo || !c.geo) return;
      if (tNow < b.t_start_ky) return;
      const frac = b.duration_ky > 0 ? Math.max(0, Math.min(1, (tNow - b.t_start_ky) / b.duration_ky)) : 1;
      const ex = p.geo.x + frac * (c.geo.x - p.geo.x);
      const ey = p.geo.y + frac * (c.geo.y - p.geo.y);
      const col = b.island_jump ? cWarn : cBorder;
      svg += '<line x1="' + sx(p.geo.x).toFixed(1) + '" y1="' + sy(p.geo.y).toFixed(1) + '" x2="' + sx(ex).toFixed(1) + '" y2="' + sy(ey).toFixed(1) + '" stroke="' + col + '" stroke-width="' + (b.island_jump ? '1.8' : '1.1') + '"' + (b.island_jump ? ' stroke-dasharray="3 2"' : '') + ' opacity="0.75" />';
    });

    // Contemporaneous loan arrows near tNow
    const activeById = {};
    activeLineages.forEach(a => { activeById[a.id] = a; });
    (fam.loans || []).forEach(ln => {
      if (Math.abs(ln.time_ky - tNow) > 0.35) return;
      const rec = activeById[ln.recipient_node_id] || (nodeById[ln.recipient_node_id] && nodeById[ln.recipient_node_id].geo);
      const don = ln.donor_node_id ? (activeById[ln.donor_node_id] || (nodeById[ln.donor_node_id] && nodeById[ln.donor_node_id].geo)) : null;
      if (!rec || !don) return;
      svg += '<line x1="' + sx(don.x).toFixed(1) + '" y1="' + sy(don.y).toFixed(1) + '" x2="' + sx(rec.x).toFixed(1) + '" y2="' + sy(rec.y).toFixed(1) + '" stroke="' + cLoan + '" stroke-width="2.2" stroke-dasharray="4 2" />';
    });

    // Active lineage dots
    activeLineages.forEach(a => {
      const px = sx(a.x);
      const py = sy(a.y);
      const selected = state.selectedNodeId === a.id || (a.branchId && state.selectedBranchId === a.branchId);
      const col = selected ? cPrimary : (a.jump ? cWarn : cChart2);
      svg += '<circle data-geo-node="' + esc(a.id) + '" data-geo-branch="' + esc(a.branchId || '') + '" cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="' + (selected ? '7' : '5.2') + '" fill="' + col + '" stroke="' + cFg + '" stroke-width="' + (selected ? '2' : '1') + '" class="cursor-pointer">' +
        '<title>' + esc(a.id + ' | s_i=' + fmtNum(a.isolation, 2) + (a.jump ? ' | Island jump' : '')) + '</title></circle>';
      svg += '<text x="' + (px + 7).toFixed(1) + '" y="' + (py + 4).toFixed(1) + '" font-size="12" fill="' + (selected ? cPrimary : cFg) + '" font-weight="' + (selected ? '700' : '400') + '" class="pointer-events-none">' + esc(a.id) + '</text>';
    });

    svg += '<text x="' + cx0 + '" y="' + (H - 6) + '" text-anchor="middle" font-size="12" fill="' + cMuted + '">t = ' + tNow.toFixed(2) + ' ky · ' + activeLineages.length + ' active lineages</text>';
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

    // Build Phoneme Class lookup map
    const classMap = {};
    (fam.phoneme_classes || []).forEach(c => { classMap[c.class_id] = c.members || []; });

    // Branch cascade rules
    const bRules = selBranch ? ((fam.branch_rules && fam.branch_rules[selBranch.id]) || []) : [];
    const bEvents = selBranch ? (fam.events || []).filter(e => e.branch_id === selBranch.id) : [];

    const rulesHtml = bRules.length
      ? bRules.map(r => {
          const flags = [];
          if (r.merger) flags.push('<span class="px-1.5 py-0.5 rounded text-xs border border-[var(--error)] text-[var(--error)]">MERGER</span>');
          if (r.split) flags.push('<span class="px-1.5 py-0.5 rounded text-xs border border-[var(--chart-2)] text-[var(--chart-2)]">SPLIT</span>');
          if (r.tonogenesis) flags.push('<span class="px-1.5 py-0.5 rounded text-xs border border-[var(--chart-4)] text-[var(--chart-4)]">TONOGENESIS</span>');
          const deltaStr = Object.entries(r.delta || {}).map(([k, v]) => v + k).join(', ');
          const classHints = (r.classes || []).map(cid => {
            const mem = (classMap[cid] || []).slice(0, 10).join(' ');
            return '<span class="text-xs text-[var(--muted-foreground)] font-mono">$' + esc(cid) + '={' + esc(mem) + '}</span>';
          }).join(' ');
          return (
            '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)] space-y-1">' +
            '  <div class="flex flex-wrap items-center justify-between gap-2">' +
            '    <span class="font-mono text-xs font-semibold text-[var(--foreground)]">#' + esc(r.step_order) + ' · ' + esc(r.dsl) + '</span>' +
            '    <span class="text-xs font-mono text-[var(--muted-foreground)]">t=' + fmtNum(r.time_ky, 2) + ' ky · ' + esc(r.family) + ' · ' + esc(r.affected) + ' forms</span>' +
            '  </div>' +
            (deltaStr || flags.length ? '<div class="flex flex-wrap items-center gap-1.5 text-xs">' + (deltaStr ? '<span class="font-mono text-[var(--code-foreground)]">Δ[' + esc(deltaStr) + ']</span>' : '') + flags.join(' ') + '</div>' : '') +
            (classHints ? '<div class="flex flex-wrap gap-2">' + classHints + '</div>' : '') +
            '</div>'
          );
        }).join('')
      : '<p class="text-xs text-[var(--muted-foreground)]">No sound-change rules on this branch.</p>';

    const nonRuleEvents = bEvents.filter(e => e.kind !== 'sound_change');
    const eventsHtml = nonRuleEvents.length
      ? nonRuleEvents.map(e => (
          '<div class="flex flex-wrap items-center justify-between gap-2 py-1.5 border-b border-[var(--card-border)] last:border-0 text-xs">' +
          '  <span class="font-mono font-medium text-[var(--foreground)]">' + esc(e.kind) +
          (e.donor_node_id ? ' (donor ' + esc(e.donor_node_id) + ')' : '') + '</span>' +
          '  <span class="font-mono text-[var(--muted-foreground)]">t=' + fmtNum(e.time_ky, 2) + ' ky · ' + esc((e.concepts || []).slice(0, 4).join(', ')) + (Number(e.num_concepts) > 4 ? ' +' + esc(Number(e.num_concepts) - 4) : '') + '</span>' +
          '</div>'
        )).join('')
      : '<p class="text-xs text-[var(--muted-foreground)]">No non-phonological events on this branch.</p>';

    const invHtml = (selNode && selNode.inventory && selNode.inventory.length)
      ? selNode.inventory.map(p => '<span class="inline-block px-1.5 py-0.5 rounded text-xs font-mono border border-[var(--border)] bg-[var(--content)] text-[var(--foreground)]">' + esc(p) + '</span>').join(' ')
      : '<span class="text-xs text-[var(--muted-foreground)]">Inventory not recorded.</span>';

    const tonesEntries = (selNode && selNode.tones) ? Object.entries(selNode.tones) : [];
    const tonesHtml = tonesEntries.length
      ? tonesEntries.map(([k, v]) => '<span class="inline-block px-2 py-0.5 rounded text-xs font-mono border border-[var(--chart-4)] text-[var(--chart-4)]">' + esc(k + ' → ' + v) + '</span>').join(' ')
      : '<span class="text-xs text-[var(--muted-foreground)]">Atonal at this node</span>';

    const geoSummary = (selNode && selNode.geo)
      ? 'x=' + fmtNum(selNode.geo.x, 2) + ', y=' + fmtNum(selNode.geo.y, 2) + ' · isolation s=' + fmtNum(selNode.geo.isolation, 2) + ' · clock r_e=' + fmtNum(selNode.geo.rate_mult, 2) + (selNode.geo.island_jump ? ' · ISLAND JUMP' : '')
      : 'No geography data';

    return (
      '<div class="space-y-3">' +
      '  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
      '    <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
      '      <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Time-Calibrated Cladogram</h2>' +
      '        <label class="inline-flex items-center gap-1.5 text-xs text-[var(--muted-foreground)] cursor-pointer">' +
      '          <input id="sp-toggle-loans" type="checkbox" class="accent-[var(--primary)]"' + (state.showLoanArcs ? ' checked' : '') + ' />' +
      '          <span>Loan arcs (' + (fam.loans || []).length + ')</span>' +
      '        </label>' +
      '      </div>' +
      '      <div id="sp-clado-wrap" class="overflow-x-auto pt-2">' + cladoSvg + '</div>' +
      '      <p class="text-xs text-[var(--muted-foreground)] pt-1">Click any node or branch to inspect its phoneme inventory, tones, and chronological sound-rule cascade. Stroke width encodes clock rate r_e.</p>' +
      '    </div>' +
      '    <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0 flex flex-col justify-between">' +
      '      <div>' +
      '        <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '          <h2 class="text-sm font-semibold text-[var(--foreground)]">2D OU Habitat & Isolation</h2>' +
      '          <button id="sp-play-btn" type="button" class="px-2.5 py-1 rounded border border-[var(--border)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-medium text-[var(--foreground)]">' + (state.playing ? 'Pause' : 'Play') + '</button>' +
      '        </div>' +
      '        <div id="sp-geo-wrap" class="pt-2">' + geoRes.svg + '</div>' +
      '      </div>' +
      '      <div class="pt-2 border-t border-[var(--card-border)] space-y-1.5">' +
      '        <div class="flex items-center justify-between text-xs text-[var(--muted-foreground)]">' +
      '          <span>Time Scrubber</span>' +
      '          <span id="sp-time-readout" class="font-mono tabular-nums text-[var(--foreground)]">t = ' + state.timeKy.toFixed(2) + ' / ' + maxT.toFixed(2) + ' ky</span>' +
      '        </div>' +
      '        <input id="sp-time-slider" type="range" min="0" max="' + maxT.toFixed(3) + '" step="' + Math.max(0.02, maxT / 100).toFixed(3) + '" value="' + state.timeKy.toFixed(3) + '" class="w-full accent-[var(--primary)]" />' +
      '      </div>' +
      '    </div>' +
      '  </div>' +
      '  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
      '    <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--card-border)] pb-2">' +
      '        <h3 class="text-sm font-semibold text-[var(--foreground)]">Node: ' + esc(selNode ? selNode.id : '—') + '</h3>' +
      '        <span class="text-xs font-mono text-[var(--muted-foreground)]">' + (selNode && selNode.is_leaf ? 'Leaf' : 'Internal') + ' · t=' + fmtNum(selNode && selNode.t_end_ky, 2) + ' ky</span>' +
      '      </div>' +
      '      <div class="text-xs font-mono text-[var(--muted-foreground)]">' + esc(geoSummary) + '</div>' +
      '      <div><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Phoneme Inventory (' + ((selNode && selNode.inventory) ? selNode.inventory.length : 0) + ')</div><div class="flex flex-wrap gap-1">' + invHtml + '</div></div>' +
      '      <div><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Tonal Map</div><div class="flex flex-wrap gap-1">' + tonesHtml + '</div></div>' +
      '    </div>' +
      '    <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--card-border)] pb-2">' +
      '        <h3 class="text-sm font-semibold text-[var(--foreground)]">Branch Cascade: ' + esc(selBranch ? selBranch.id : 'Root (no incoming branch)') + '</h3>' +
      '        <span class="text-xs font-mono text-[var(--muted-foreground)]">' + bRules.length + ' rules · ' + nonRuleEvents.length + ' other events</span>' +
      '      </div>' +
      '      <div class="space-y-1.5">' + rulesHtml + '</div>' +
      '      <div class="pt-2 border-t border-[var(--card-border)]"><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Branch Events (Contact, Morphology, Shifts, Noise)</div>' + eventsHtml + '</div>' +
      '    </div>' +
      '  </div>' +
      '</div>'
    );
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

    const geoWrap = document.getElementById('sp-geo-wrap');
    if (geoWrap) {
      geoWrap.querySelectorAll('[data-geo-node]').forEach(el => {
        el.addEventListener('click', () => {
          const nid = el.getAttribute('data-geo-node');
          const bid = el.getAttribute('data-geo-branch');
          state.selectedNodeId = nid;
          state.selectedBranchId = bid || null;
          renderContent();
        });
      });
    }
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
    if (playBtn) playBtn.textContent = state.playing ? 'Pause' : 'Play';
    wirePhyloSvgHandlers(fam);
  }

  function wirePhyloEvents(fam) {
    const container = document.getElementById('sp-content');
    if (!container) return;

    wirePhyloSvgHandlers(fam);

    const toggleLoans = document.getElementById('sp-toggle-loans');
    if (toggleLoans) {
      toggleLoans.addEventListener('change', () => {
        state.showLoanArcs = toggleLoans.checked;
        updatePhyloTimeVisuals(fam, false);
      });
    }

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

    const filterButtons = [
      { id: 'all', label: 'All (' + concepts.length + ')' },
      { id: 'loan', label: 'Loans' },
      { id: 'sem_shift', label: 'Sem. Shift' },
      { id: 'compound', label: 'Compound' },
      { id: 'paradigm', label: 'Paradigm' },
      { id: 'noise', label: 'Noise' }
    ].map(f => {
      const act = state.conceptFilter === f.id;
      const cls = act
        ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]'
        : 'bg-[var(--content)] text-[var(--muted-foreground)] border-[var(--border)]';
      return '<button type="button" data-cfilter="' + f.id + '" class="px-2 py-1 rounded border text-xs ' + cls + '">' + esc(f.label) + '</button>';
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

    // Table of forms at every internal node and leaf
    const rowsHtml = nodes.map(n => {
      const flist = formsByNode[n.id] || [];
      const isTraceTarget = n.id === state.traceTargetNodeId;
      const indentPx = (Number(n.depth) || 0) * 14;
      const rowBg = isTraceTarget ? 'bg-[var(--accent)]' : '';
      if (!flist.length) {
        return '<tr class="border-b border-[var(--card-border)] ' + rowBg + '">' +
          '<td class="py-1.5 px-2 text-xs font-mono" style="padding-left:' + (8 + indentPx) + 'px">' + esc(n.id) + '</td>' +
          '<td colspan="4" class="py-1.5 px-2 text-xs text-[var(--muted-foreground)]">—</td></tr>';
      }
      return flist.map((f, fIdx) => {
        const cogLabel = state.showGroundTruth ? (f.etymon_id || '—') : (f.blind_cog_id || '—');
        return (
          '<tr data-trace-node="' + esc(n.id) + '" class="border-b border-[var(--card-border)] hover:bg-[var(--accent)] cursor-pointer ' + rowBg + '">' +
          '  <td class="py-1.5 px-2 text-xs font-mono whitespace-nowrap" style="padding-left:' + (8 + indentPx) + 'px">' +
          '    <span class="' + (n.is_leaf ? 'font-semibold text-[var(--foreground)]' : 'text-[var(--muted-foreground)]') + '">' +
          (n.is_leaf ? '└ ' : '▸ ') + esc(n.id) + (fIdx > 0 ? ' (syn)' : '') + '</span>' +
          '  </td>' +
          '  <td class="py-1.5 px-2 text-xs font-mono tabular-nums text-[var(--muted-foreground)] whitespace-nowrap">' + fmtNum(n.t_end_ky, 2) + ' ky</td>' +
          '  <td class="py-1.5 px-2 text-xs font-mono font-semibold text-[var(--foreground)] whitespace-nowrap">' + (n.is_leaf ? '' : '*') + esc(f.form) + '</td>' +
          '  <td class="py-1.5 px-2">' + renderMorphTokens(f.tokens, f.slices) + '</td>' +
          '  <td class="py-1.5 px-2 text-xs font-mono whitespace-nowrap">' +
          '    <span class="text-[var(--muted-foreground)] mr-1">' + esc(cogLabel) + '</span>' +
          renderBadges(f.badges) +
          '  </td>' +
          '</tr>'
        );
      }).join('');
    }).join('');

    // Step-by-Step Root-to-Leaf Derivation Trace
    const tracePath = state.traceTargetNodeId ? getAncestorPath(fam, state.traceTargetNodeId) : [];
    const pathBranches = new Set();
    for (let i = 1; i < tracePath.length; i++) {
      pathBranches.add(tracePath[i - 1].id + '->' + tracePath[i].id);
    }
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
      const inBranch = idx > 0 ? (tracePath[idx - 1].id + '->' + node.id) : null;
      const steps = inBranch ? (pathStepsByBranch[inBranch] || []) : [];

      const stepsBlock = inBranch
        ? (steps.length
            ? steps.map(st => (
                '<div class="ml-4 pl-3 border-l-2 border-[var(--primary)] py-1 text-xs space-y-0.5">' +
                '  <div class="flex flex-wrap items-center gap-1.5">' +
                '    <span class="px-1.5 py-0.5 rounded font-mono font-semibold border border-[var(--primary)] text-[var(--primary)]">' + esc(st.tag) + '</span>' +
                '    <span class="font-mono text-[var(--muted-foreground)]">' + esc(st.branch_id) + ' @ ' + fmtNum(st.time_ky, 2) + ' ky</span>' +
                (st.rule_dsl ? '<span class="font-mono text-[var(--foreground)]">' + esc(st.rule_dsl) + '</span>' : '') +
                '  </div>' +
                (st.note ? '<div class="font-mono text-[var(--code-foreground)]">' + esc(st.note) + '</div>' : '') +
                '</div>'
              )).join('')
            : '<div class="ml-4 pl-3 border-l-2 border-[var(--border)] py-1 text-xs text-[var(--muted-foreground)] font-mono">' + esc(inBranch) + ' · inherited unchanged (COPY)</div>')
        : '';

      const nodeCard =
        '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)]">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2">' +
        '    <span class="text-xs font-mono font-semibold text-[var(--foreground)]">' + esc(node.id) + (node.is_root ? ' (Proto-Root)' : (node.is_leaf ? ' (Leaf)' : ' (Proto-Node)')) + '</span>' +
        '    <span class="text-xs font-mono text-[var(--muted-foreground)]">t = ' + fmtNum(node.t_end_ky, 2) + ' ky</span>' +
        '  </div>' +
        (f
          ? '<div class="mt-1.5 flex flex-wrap items-center gap-2">' +
            '  <span class="text-sm font-mono font-bold text-[var(--foreground)]">' + (node.is_leaf ? '' : '*') + esc(f.form) + '</span>' +
            '  <div>' + renderMorphTokens(f.tokens, f.slices) + '</div>' +
            renderBadges(f.badges) +
            '</div>'
          : '<div class="mt-1 text-xs text-[var(--muted-foreground)]">Unattested</div>') +
        '</div>';

      return stepsBlock + nodeCard;
    }).join('');

    const legendItems = [
      ['ROOT', 'root'], ['PREFIX', 'prefix'], ['SUFFIX', 'suffix'], ['COMPOUND', 'compound_stem'], ['REDUP', 'reduplicant']
    ].map(([lbl, r]) =>
      '<span class="inline-flex items-center gap-1 text-xs font-mono"><span class="inline-block w-2.5 h-2.5 rounded-sm" style="background:' + roleColorVar(r) + '"></span>' + lbl + '</span>'
    ).join(' ');

    const bodyHtml = filtered.length
      ? (
          '  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
          '    <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
          '      <h2 class="text-sm font-semibold text-[var(--foreground)] pb-2 border-b border-[var(--card-border)]">Forms Across Tree (' + esc(cid || '—') + ') — click a row to trace</h2>' +
          '      <div class="overflow-x-auto">' +
          '        <table class="w-full text-left border-collapse">' +
          '          <thead><tr class="border-b border-[var(--border)] text-xs text-[var(--muted-foreground)]">' +
          '            <th class="py-1.5 px-2">Node</th><th class="py-1.5 px-2">Time</th><th class="py-1.5 px-2">Form</th><th class="py-1.5 px-2">Morpheme Slices & Tones</th><th class="py-1.5 px-2">' + (state.showGroundTruth ? 'Etymon' : 'Blind COG') + ' / Events</th>' +
          '          </tr></thead>' +
          '          <tbody>' + rowsHtml + '</tbody>' +
          '        </table>' +
          '      </div>' +
          '    </div>' +
          '    <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0 space-y-2">' +
          '      <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
          '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Root-to-Leaf Derivation Trace</h2>' +
          '        <select id="sp-trace-node-select" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)]">' +
          nodes.map(n => '<option value="' + esc(n.id) + '"' + (n.id === state.traceTargetNodeId ? ' selected' : '') + '>' + esc(n.id + (n.is_leaf ? ' (leaf)' : '')) + '</option>').join('') +
          '        </select>' +
          '      </div>' +
          '      <div class="space-y-1.5">' + traceHtml + '</div>' +
          '    </div>' +
          '  </div>'
        )
      : '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 text-xs text-[var(--muted-foreground)]">No concepts match current filter. Clear the search query or switch back to "All" to inspect forms and derivations.</div>';

    return (
      '<div class="space-y-3">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">' +
      '    <div class="flex flex-wrap items-center justify-between gap-2">' +
      '      <div class="flex flex-wrap items-center gap-2 flex-1 min-w-[200px]">' +
      '        <input id="sp-concept-search" type="search" value="' + esc(state.conceptSearch) + '" placeholder="Search concept or etymon..." class="px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs text-[var(--foreground)] min-w-[160px]" />' +
      '        <select id="sp-concept-select" class="px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)] max-w-full"' + (filtered.length ? '' : ' disabled') + '>' + conceptOptions + '</select>' +
      '        <button id="sp-mobile-filters-btn" type="button" class="sm:hidden px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-medium text-[var(--foreground)]">' + (state.mobileFiltersOpen ? 'Hide Filters ▴' : 'Filters & Legend ▾') + '</button>' +
      '      </div>' +
      '      <label class="' + (state.mobileFiltersOpen ? 'inline-flex' : 'hidden') + ' sm:inline-flex items-center gap-1.5 text-xs text-[var(--foreground)] cursor-pointer">' +
      '        <input id="sp-toggle-truth" type="checkbox" class="accent-[var(--primary)]"' + (state.showGroundTruth ? ' checked' : '') + ' />' +
      '        <span>Show Ground-Truth ETY_* & Glosses</span>' +
      '      </label>' +
      '    </div>' +
      '    <div id="sp-concept-secondary" class="' + (state.mobileFiltersOpen ? 'flex' : 'hidden') + ' sm:flex flex-wrap items-center justify-between gap-2">' +
      '      <div class="flex flex-wrap items-center gap-1.5">' + filterButtons + '</div>' +
      '      <div class="flex flex-wrap items-center gap-2">' + legendItems + '</div>' +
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
    const truthEl = document.getElementById('sp-toggle-truth');
    if (truthEl) {
      truthEl.addEventListener('change', () => {
        state.showGroundTruth = truthEl.checked;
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
      tr.addEventListener('click', () => {
        state.traceTargetNodeId = tr.getAttribute('data-trace-node');
        renderContent();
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
      return '<div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 text-xs text-[var(--muted-foreground)]">No inflectional paradigms recorded for this family (morphology profile: ' + esc(par.profile || 'unknown') + ').</div>';
    }
    if (!pConcepts.includes(state.paradigmConceptId)) {
      state.paradigmConceptId = pConcepts[0];
    }
    const cid = state.paradigmConceptId;
    const entry = par.by_concept[cid];
    const cellsOrder = entry.cells_order || [];
    const nodes = fam.tree.nodes || [];

    const optionsHtml = pConcepts.map(c => {
      const e = par.by_concept[c];
      const hasMorphEv = Object.values(e.by_node || {}).some(v => (v.badges || []).length > 0);
      return '<option value="' + esc(c) + '"' + (c === cid ? ' selected' : '') + '>' + esc(c + ' (' + e.pos + ', ' + (e.cells_order || []).length + ' cells' + (hasMorphEv ? ', ANALOGY/SHIFT' : '') + ')') + '</option>';
    }).join('');

    // Detect paradigm oracle comparisons for this concept
    const pComps = Object.values((fam.oracle && fam.oracle.records) || {})
      .filter(r => r.concept_id === cid && r.pcomp)
      .map(r => ({ node_id: r.node_id, ...r.pcomp }));

    const pCompHtml = pComps.length
      ? '<div class="grid grid-cols-1 sm:grid-cols-3 gap-2">' + pComps.map(pc => (
          '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)] text-xs space-y-1">' +
          '  <div class="flex items-center justify-between"><span class="font-mono font-semibold text-[var(--foreground)]">' + esc(pc.node_id) + '</span>' +
          '    <span class="px-1.5 py-0.5 rounded font-mono border ' + (pc.resolves ? 'border-[var(--success)] text-[var(--success)]' : 'border-[var(--border)] text-[var(--muted-foreground)]') + '">' + (pc.resolves ? 'PARADIGM RESOLVES' : 'UNCHANGED') + '</span></div>' +
          '  <div class="font-mono text-[var(--muted-foreground)]">Fiber: citation=' + esc(pc.cit_fs) + ' → paradigm=' + esc(pc.par_fs) + '</div>' +
          '  <div class="font-mono text-[var(--muted-foreground)]">LOO-CTMC P(truth): ' + fmtNum(pc.cit_post, 3) + ' → ' + fmtNum(pc.par_post, 3) + '</div>' +
          '</div>'
        )).join('') + '</div>'
      : '';

    const rowsHtml = nodes.map(n => {
      const nodePar = entry.by_node[n.id];
      if (!nodePar) return '';
      const indentPx = (Number(n.depth) || 0) * 12;
      // Check stem allomorphy across cells (root tokens differ between citation and oblique)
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

      const cellTds = cellsOrder.map(cellId => {
        const cell = nodePar.cells[cellId];
        if (!cell) return '<td class="py-2 px-2 text-xs text-[var(--muted-foreground)]">—</td>';
        const isCit = cell.is_citation || cellId === nodePar.citation_cell_id;
        return (
          '<td class="py-2 px-2 align-top ' + (isCit ? 'bg-[var(--accent)]' : '') + '">' +
          '  <div class="text-xs font-mono font-semibold text-[var(--foreground)]">' +
          (n.is_leaf ? '' : '*') + esc(cell.form) +
          (isCit ? ' <span class="text-[var(--primary)]" title="Citation cell">★</span>' : '') +
          '  </div>' +
          '  <div class="mt-0.5">' + renderMorphTokens(cell.tokens, cell.slices) + '</div>' +
          '</td>'
        );
      }).join('');

      return (
        '<tr class="border-b border-[var(--card-border)]">' +
        '  <td class="py-2 px-2 text-xs font-mono whitespace-nowrap" style="padding-left:' + (8 + indentPx) + 'px">' +
        '    <div class="' + (n.is_leaf ? 'font-semibold text-[var(--foreground)]' : 'text-[var(--muted-foreground)]') + '">' + esc(n.id) + '</div>' +
        '    <div class="mt-0.5 flex flex-wrap gap-1">' + renderBadges(rowBadges) + '</div>' +
        '  </td>' +
        cellTds +
        '</tr>'
      );
    }).join('');

    return (
      '<div class="space-y-3">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center justify-between gap-2">' +
      '    <div class="flex flex-wrap items-center gap-2">' +
      '      <span class="text-xs text-[var(--muted-foreground)]">Paradigm Concept</span>' +
      '      <select id="sp-par-concept" class="px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)]">' + optionsHtml + '</select>' +
      '    </div>' +
      '    <div class="text-xs font-mono text-[var(--muted-foreground)]">Profile: <strong class="text-[var(--foreground)]">' + esc(par.profile) + '</strong> · ★ = citation cell · stem allomorphy = Sturtevant alternation</div>' +
      '  </div>' +
      pCompHtml +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 overflow-x-auto">' +
      '    <table class="w-full text-left border-collapse">' +
      '      <thead><tr class="border-b border-[var(--border)] text-xs text-[var(--muted-foreground)]">' +
      '        <th class="py-1.5 px-2">Node / Events</th>' +
      cellsOrder.map(cidCell => '<th class="py-1.5 px-2 font-mono">' + esc(cidCell) + '</th>').join('') +
      '      </tr></thead>' +
      '      <tbody>' + rowsHtml + '</tbody>' +
      '    </table>' +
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
  // TAB 4: 3-Level Identifiability Oracle
  // -------------------------------------------------------------------------
  function buildFailureBarSvg(fmc) {
    const entries = Object.entries(fmc || {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
    if (!entries.length) {
      return '<p class="text-xs text-[var(--muted-foreground)]">No failure modes recorded for this slice.</p>';
    }
    const maxV = Math.max(1, ...entries.map(([, v]) => v));
    const W = 520, rowH = 26, padL = 225, padR = 46, padT = 8;
    const H = padT + entries.length * rowH + 8;
    const barW = W - padL - padR;

    const cFg = cssVar('--foreground', '#111');
    const cMuted = cssVar('--muted-foreground', '#666');
    const cSuccess = cssVar('--success', '#15803d');
    const cErr = cssVar('--error', '#b91c1c');
    const cWarn = cssVar('--warning', '#b45309');

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto min-w-[520px]" role="img" aria-label="Failure mode counts">';
    entries.forEach(([mode, cnt], i) => {
      const y = padT + i * rowH;
      const w = Math.max(4, (cnt / maxV) * barW);
      const col = mode.startsWith('identifiable') ? cSuccess : (mode.includes('tie') || mode.includes('ambiguity') ? cWarn : cErr);
      svg += '<text x="' + (padL - 8) + '" y="' + (y + 16) + '" text-anchor="end" font-size="12" fill="' + cFg + '">' + esc(mode) + '</text>';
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
      { label: 'Evaluated', value: summary.n },
      { label: 'L0 Etymon ID', value: pct(summary.l0) },
      { label: 'L1 Exact Fiber=1', value: pct(summary.l1_ex) },
      { label: 'L1 Tie Bound', value: pct(summary.l1_tub) },
      { label: 'L2 LOO-CTMC Exact', value: pct(summary.l2_l_ex) + ' (NED ' + fmtNum(summary.l2_l_ned, 2) + ')' },
      { label: 'L2 Sankoff Exact', value: pct(summary.l2_s_ex) + ' (NED ' + fmtNum(summary.l2_s_ned, 2) + ')' },
      { label: 'Hoenigswald / Nat.', value: fmtNum(summary.hoen, 2) + ' / ' + fmtNum(summary.nat, 2) }
    ] : [];

    const metricsHtml = metrics.map(m => (
      '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded px-2.5 py-2">' +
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
          '  <button type="button" data-ora-key="' + esc(key) + '" ' +
          '    title="' + esc(nid + ' × ' + c.id + ': ' + cell.v + ', fiber=' + cell.fs) + '" ' +
          '    class="w-full min-w-[44px] px-1.5 py-1 rounded text-xs font-mono border ' + ring + '" ' +
          '    style="border-color:' + colVar + ';color:' + colVar + ';">' +
          (isVal ? '✓' : (isUnd ? '×' : '~')) + ' F' + esc(cell.fs) +
          '  </button>' +
          '</td>'
        );
      }).join('');
      return '<tr class="border-b border-[var(--card-border)]"><td class="py-1 px-2 text-xs font-mono text-[var(--foreground)] whitespace-nowrap">' + esc(c.id) + '</td>' + cells + '</tr>';
    }).join('');

    // Selected cell deep-dive
    const selRec = records[state.oracleSelectedKey];
    const selCell = selRec && selRec.rv && selRec.rv[rvKey];
    let detailHtml = '<p class="text-xs text-[var(--muted-foreground)]">Click any cell in the matrix to inspect slot fibers, tie alternatives, and Level II ceilings.</p>';
    if (selRec && selCell) {
      const protoForms = (fam.forms && fam.forms[selRec.concept_id] && fam.forms[selRec.concept_id][selRec.node_id]) || [];
      const trueFormStr = protoForms.length ? protoForms[0].tokens.join(' ') : '—';
      const isVal = selCell.v === 'validated_target';
      const vCol = isVal ? 'var(--success)' : (selCell.v === 'underdetermined' ? 'var(--error)' : 'var(--warning)');

      const altsHtml = (selCell.ta && selCell.ta.length)
        ? selCell.ta.map(a => '<span class="inline-block px-2 py-0.5 rounded text-xs font-mono border border-[var(--error)] text-[var(--error)]">*' + esc(a) + '</span>').join(' ')
        : '<span class="text-xs text-[var(--muted-foreground)]">None (unique under true cascade)</span>';

      const slotsRows = (selCell.slots || []).map(sl => (
        '<tr class="border-b border-[var(--card-border)] text-xs font-mono">' +
        '  <td class="py-1 px-2">#' + esc(sl[0]) + '</td>' +
        '  <td class="py-1 px-2 font-semibold text-[var(--foreground)]">' + esc(sl[1]) + '</td>' +
        '  <td class="py-1 px-2">' + esc(sl[2]) + '</td>' +
        '  <td class="py-1 px-2 text-[var(--muted-foreground)]">' + esc(sl[3]) + '</td>' +
        '  <td class="py-1 px-2">' + esc((sl[4] || []).join(', ')) + (Number(sl[2]) > (sl[4] || []).length ? ' …' : '') + '</td>' +
        '</tr>'
      )).join('');

      const pcompBlock = selRec.pcomp
        ? '<div class="p-2.5 rounded border border-[var(--card-border)] bg-[var(--content)] text-xs space-y-1">' +
          '  <div class="font-semibold text-[var(--foreground)]">Citation-Only vs. With-Paradigms Comparison</div>' +
          '  <div class="font-mono text-[var(--muted-foreground)]">Fiber size: citation_only=' + esc(selRec.pcomp.cit_fs) + ' vs. with_paradigms=' + esc(selRec.pcomp.par_fs) + '</div>' +
          '  <div class="font-mono text-[var(--muted-foreground)]">LOO-CTMC P(truth): citation_only=' + fmtNum(selRec.pcomp.cit_post, 3) + ' vs. with_paradigms=' + fmtNum(selRec.pcomp.par_post, 3) + ' · resolves=' + (selRec.pcomp.resolves ? 'YES' : 'no') + '</div>' +
          '</div>'
        : '';

      const l0 = selRec.l0 || {};
      detailHtml =
        '<div class="space-y-2.5">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
        '    <div><span class="text-sm font-mono font-bold text-[var(--foreground)]">' + esc(selRec.node_id + ' × ' + selRec.concept_id) + '</span>' +
        '      <span class="ml-2 text-xs font-mono text-[var(--muted-foreground)]">True: *' + esc(trueFormStr) + '</span></div>' +
        '    <span class="px-2 py-0.5 rounded text-xs font-mono font-semibold border" style="border-color:' + vCol + ';color:' + vCol + ';">' + esc(String(selCell.v || 'unknown').toUpperCase()) + ' (fiber=' + esc(selCell.fs) + ')</span>' +
        '  </div>' +
        (selCell.note ? '<div class="text-xs text-[var(--muted-foreground)]">' + esc(selCell.note) + '</div>' : '') +
        '  <div class="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">' +
        '    <div class="p-2 rounded border border-[var(--card-border)] bg-[var(--content)] space-y-0.5 font-mono">' +
        '      <div class="font-sans font-semibold text-[var(--foreground)]">Level 0 (Onomasiological)</div>' +
        '      <div>etymon_id=' + (l0.id ? 'YES' : 'NO') + ' · competing=' + esc(l0.comp) + '</div>' +
        '      <div>cognate_leaves=' + pct(l0.frac) + ' · homoplasy=' + (l0.hom ? 'YES' : 'no') + '</div>' +
        '    </div>' +
        '    <div class="p-2 rounded border border-[var(--card-border)] bg-[var(--content)] space-y-0.5 font-mono">' +
        '      <div class="font-sans font-semibold text-[var(--foreground)]">Level II Reference Reconstructors</div>' +
        '      <div>LOO-CTMC: *' + esc(selCell.l_tok || '—') + ' (P=' + fmtNum(selCell.l_post, 3) + ', NED=' + fmtNum(selCell.l_ned, 2) + ')</div>' +
        '      <div>Sankoff: *' + esc(selCell.s_tok || '—') + ' (NED=' + fmtNum(selCell.s_ned, 2) + ')</div>' +
        '      <div>Hoenigswald=' + fmtNum(selCell.hoen, 3) + ' · Naturalness=' + fmtNum(selCell.nat, 3) + '</div>' +
        '    </div>' +
        '  </div>' +
        '  <div><div class="text-xs font-medium text-[var(--muted-foreground)] mb-1">Competing Counterfactual Tie Alternatives</div><div class="flex flex-wrap gap-1.5">' + altsHtml + '</div></div>' +
        pcompBlock +
        '  <div class="overflow-x-auto">' +
        '    <table class="w-full text-left border-collapse">' +
        '      <thead><tr class="border-b border-[var(--border)] text-xs text-[var(--muted-foreground)]">' +
        '        <th class="py-1 px-2">Slot</th><th class="py-1 px-2">True</th><th class="py-1 px-2">Fiber</th><th class="py-1 px-2">Failure Mode</th><th class="py-1 px-2">Candidates</th>' +
        '      </tr></thead>' +
        '      <tbody>' + slotsRows + '</tbody>' +
        '    </table>' +
        '  </div>' +
        '</div>';
    }

    return (
      '<div class="space-y-3">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">' +
      '    <div class="flex flex-wrap items-center gap-2">' +
      '      <label class="text-xs text-[var(--muted-foreground)] flex items-center gap-1.5">Regime' +
      '        <select id="sp-ora-regime" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)]">' +
      regimes.map(r => '<option value="' + esc(r) + '"' + (r === state.oracleRegime ? ' selected' : '') + '>' + esc(r) + '</option>').join('') +
      '        </select></label>' +
      '      <label class="text-xs text-[var(--muted-foreground)] flex items-center gap-1.5">View' +
      '        <select id="sp-ora-view" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)]">' +
      views.map(v => '<option value="' + esc(v) + '"' + (v === state.oracleView ? ' selected' : '') + '>' + esc(v) + '</option>').join('') +
      '        </select></label>' +
      '      <label class="text-xs text-[var(--muted-foreground)] flex items-center gap-1.5">Subset' +
      '        <select id="sp-ora-subset" class="px-2 py-1 rounded border border-[var(--border)] bg-[var(--content)] text-xs font-mono text-[var(--foreground)]">' +
      subsets.map(sub => '<option value="' + esc(sub) + '"' + (sub === state.oracleSubset ? ' selected' : '') + '>' + esc(sub) + '</option>').join('') +
      '        </select></label>' +
      '    </div>' +
      '    <div class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2">' + metricsHtml + '</div>' +
      '  </div>' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3">' +
      '    <h2 class="text-sm font-semibold text-[var(--foreground)] pb-1">Failure-Mode Distribution</h2>' +
      '    <div class="overflow-x-auto">' + buildFailureBarSvg(summary && summary.fmc) + '</div>' +
      '  </div>' +
      '  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">' +
      '    <div class="lg:col-span-6 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
      '      <h2 class="text-sm font-semibold text-[var(--foreground)] pb-2 border-b border-[var(--card-border)]">Internal Node × Concept Validity Matrix</h2>' +
      '      <div class="overflow-x-auto">' +
      '        <table class="w-full text-left border-collapse">' +
      '          <thead><tr class="border-b border-[var(--border)] text-xs text-[var(--muted-foreground)]">' +
      '            <th class="py-1.5 px-2">Concept</th>' +
      internalNodes.map(nid => '<th class="py-1.5 px-1 text-center font-mono">' + esc(nid) + '</th>').join('') +
      '          </tr></thead>' +
      '          <tbody>' + matrixRows + '</tbody>' +
      '        </table>' +
      '      </div>' +
      '    </div>' +
      '    <div class="lg:col-span-6 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 min-w-0">' +
      '      <h2 class="text-sm font-semibold text-[var(--foreground)] pb-2 border-b border-[var(--card-border)]">Oracle Cell Inspector</h2>' +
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
      });
    });
  }

  function renderContent() {
    const fam = curFam();
    const content = document.getElementById('sp-content');
    if (!fam || !content) return;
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
"""


def render_family_inspector_html(
    payload: Mapping[str, Any],
    *,
    title: str = "SynthPhylo Language Family Inspector",
    antigravity_ui: bool = False,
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
    """
    normalized = _normalize_payload(payload)
    embedded_data_tag = _serialize_embedded_payload(normalized)
    safe_title = html.escape(title, quote=True)
    fallback_tag = "" if antigravity_ui else f"<script>{_STANDALONE_THEME_FALLBACK_JS}</script>"

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{safe_title}</title>\n"
        f'  <script src="{TAILWIND_SCRIPT_URL}"></script>\n'
        f"  {fallback_tag}\n"
        "</head>\n"
        '<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">\n'
        '  <div class="max-w-7xl mx-auto px-3 sm:px-4 py-3 space-y-3 min-w-0">\n'
        '    <header id="sp-header" class="space-y-1"></header>\n'
        '    <main id="sp-content" class="min-w-0">\n'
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
) -> Path:
    """Extract one or more bundles and write the interactive HTML explorer (and optional JSON)."""
    payload = extract_multi_family_payload(bundle_dirs)
    html_str = render_family_inspector_html(payload, title=title, antigravity_ui=antigravity_ui)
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
