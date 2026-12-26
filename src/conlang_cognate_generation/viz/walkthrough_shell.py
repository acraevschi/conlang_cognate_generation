"""Unified 3-part HTML renderer for the LLM Harness & SynthPhylo v0.4 visual walkthroughs.

Combines:
- Part I: Unsupervised comparative reconstruction via a tool-augmented LLM harness
  (:mod:`conlang_cognate_generation.viz.walkthrough_harness`)
- Part II: De-contaminated root-to-tip language-family simulation in SynthPhylo v0.4
  (:mod:`conlang_cognate_generation.viz.walkthrough_generator`)
- Part III: Direct bridge to the interactive 8-Family Data Explorer (``inspector.html``)
- Projector-ready native ``<dialog>`` modal with a zero-dependency ISO/IEC 18004 SVG QR code
  (:mod:`conlang_cognate_generation.viz.qr_svg`)
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from conlang_cognate_generation.viz.html_renderer import (
    TAILWIND_SCRIPT_URL,
    _STANDALONE_THEME_FALLBACK_JS,
)
from conlang_cognate_generation.viz.qr_svg import render_qr_svg
from conlang_cognate_generation.viz.walkthrough_generator import (
    get_part2_chapters,
    render_part2_css,
    render_part2_html,
    render_part2_js,
)
from conlang_cognate_generation.viz.walkthrough_harness import (
    get_part1_chapters,
    render_part1_css,
    render_part1_html,
    render_part1_js,
)

DEFAULT_PUBLIC_WALKTHROUGH_URL = "https://acraevschi.github.io/conlang_cognate_generation/"

_SHELL_CSS = r"""
  #wt-shell {
    padding-left: max(0.875rem, env(safe-area-inset-left, 0px));
    padding-right: max(0.875rem, env(safe-area-inset-right, 0px));
    padding-bottom: max(2.5rem, env(safe-area-inset-bottom, 0px));
  }
  @media (min-width: 640px) {
    #wt-shell {
      padding-left: max(1.5rem, env(safe-area-inset-left, 0px));
      padding-right: max(1.5rem, env(safe-area-inset-right, 0px));
    }
  }
  h1, h2, h3 { text-wrap: balance; }
  p, li { text-wrap: pretty; }
  body { overflow-wrap: break-word; }
  :where(a, code) { overflow-wrap: anywhere; }

  #wt-topbar {
    padding-top: max(0.375rem, env(safe-area-inset-top, 0px));
    padding-left: max(0.75rem, env(safe-area-inset-left, 0px));
    padding-right: max(0.75rem, env(safe-area-inset-right, 0px));
    background: var(--background);
    background: color-mix(in srgb, var(--background) 92%, transparent);
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
  }

  .wt-chapter,
  [data-wt-chapter] {
    scroll-margin-top: calc(var(--wt-topbar-h, 6.75rem) + 0.65rem);
  }

  .wt-part-tabs {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.22rem;
    border-radius: 0.65rem;
    background: var(--content);
    border: 1px solid var(--border);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    max-width: 100%;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .wt-part-tabs::-webkit-scrollbar {
    display: none;
  }

  .wt-part-tab {
    display: inline-flex;
    align-items: center;
    gap: 0.375rem;
    padding: 0.4rem 0.8rem;
    border-radius: 0.45rem;
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.2;
    white-space: nowrap;
    color: var(--foreground);
    background: transparent;
    border: 1px solid transparent;
    cursor: pointer;
    touch-action: manipulation;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .wt-part-tab[aria-selected="false"] {
    opacity: 0.82;
  }
  .wt-part-tab:hover {
    opacity: 1;
    color: var(--foreground);
    background: var(--accent);
    border-color: color-mix(in srgb, var(--primary) 35%, var(--border));
  }
  .wt-part-tab[aria-selected="true"] {
    opacity: 1;
    color: var(--primary-foreground);
    background: var(--primary);
    border-color: var(--primary);
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.16);
  }
  .wt-part-tab:focus-visible,
  .wt-chapter-pill:focus-visible,
  .wt-action-btn:focus-visible,
  .wt-primary-nav-btn:focus-visible,
  .wt-zoom-pill:focus-visible {
    outline: 2px solid var(--primary);
    outline-offset: 2px;
  }

  .wt-primary-nav-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    padding: 0.42rem 0.85rem;
    border-radius: 0.55rem;
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.2;
    white-space: nowrap;
    color: var(--primary);
    background: color-mix(in srgb, var(--primary) 13%, var(--card));
    border: 1.5px solid var(--primary);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
    cursor: pointer;
    touch-action: manipulation;
    text-decoration: none;
    transition: background-color 0.15s ease, color 0.15s ease, transform 0.12s ease, box-shadow 0.15s ease;
  }
  .wt-primary-nav-btn:hover {
    background: var(--primary);
    color: var(--primary-foreground);
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.16);
  }
  @media (prefers-reduced-motion: no-preference) {
    .wt-primary-nav-btn:hover,
    .wt-chapter-pill:hover,
    .wt-action-btn:hover {
      transform: translateY(-1px);
    }
  }

  .wt-nav-divider {
    width: 1px;
    height: 1.35rem;
    background: var(--border);
    margin: 0 0.15rem;
  }

  .wt-chapter-strip {
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 0.375rem;
    overflow-x: auto;
    overscroll-behavior-x: contain;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
    padding-top: 0.25rem;
    padding-bottom: 0.4rem;
  }
  .wt-chapter-strip::-webkit-scrollbar {
    display: none;
  }

  .wt-chapter-label {
    flex: none;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted-foreground);
    margin-right: 0.15rem;
    user-select: none;
  }

  .wt-chapter-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    flex: none;
    padding: 0.28rem 0.68rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    line-height: 1.25;
    font-weight: 600;
    white-space: nowrap;
    color: var(--foreground);
    background: var(--card);
    border: 1px solid var(--border);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    cursor: pointer;
    touch-action: manipulation;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease, transform 0.12s ease;
  }
  .wt-chapter-pill:hover {
    color: var(--primary);
    border-color: var(--primary);
    background: var(--accent);
  }
  .wt-chapter-pill[aria-current="location"] {
    color: var(--primary);
    font-weight: 700;
    background: color-mix(in srgb, var(--primary) 13%, var(--card));
    border-color: var(--primary);
    box-shadow: inset 0 0 0 1px var(--primary);
  }

  .wt-action-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.35rem;
    padding: 0.4rem 0.68rem;
    border-radius: 0.5rem;
    font-size: 0.75rem;
    font-weight: 600;
    line-height: 1.2;
    white-space: nowrap;
    color: var(--foreground);
    background: var(--card);
    border: 1px solid var(--border);
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    cursor: pointer;
    touch-action: manipulation;
    text-decoration: none;
    transition: background-color 0.15s ease, border-color 0.15s ease, transform 0.12s ease;
  }
  .wt-action-btn:hover {
    background: var(--accent);
    border-color: var(--primary);
    color: var(--primary);
  }

  .wt-hero-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.35rem 1.25rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid var(--card-border);
  }
  .wt-interactive-cue {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.75rem;
    font-weight: 500;
    color: var(--muted-foreground);
    white-space: nowrap;
  }

  @media (max-width: 400px) {
    .wt-part-tab {
      padding: 0.35rem 0.52rem;
      font-size: 0.75rem;
    }
    .wt-action-btn,
    .wt-primary-nav-btn {
      padding: 0.35rem 0.52rem;
      font-size: 0.74rem;
    }
  }

  /* Optional 1-tap 1:1 zoom toggle for wide vector diagrams on phones */
  .wt-zoom-bar {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 0.25rem;
  }
  .wt-zoom-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.14rem 0.55rem;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted-foreground);
    background: var(--content);
    border: 1px solid var(--card-border);
    cursor: pointer;
    touch-action: manipulation;
  }
  .wt-zoom-pill[aria-pressed="true"] {
    color: var(--primary);
    border-color: var(--primary);
    background: color-mix(in srgb, var(--primary) 12%, var(--card));
  }
  .wt-svg-zoomed {
    min-width: 580px !important;
  }
  @media (min-width: 640px) {
    .wt-zoom-bar {
      display: none;
    }
    .wt-svg-zoomed {
      min-width: 0 !important;
    }
  }
  /* Scroll progress hairline (progressive enhancement, compositor-only transform) */
  .wt-scroll-progress {
    height: 2px;
    width: 100%;
    background: var(--primary);
    transform-origin: 0 50%;
    transform: scaleX(0);
  }
  @media (prefers-reduced-motion: no-preference) {
    @supports ((animation-timeline: scroll()) and (animation-range: 0% 100%)) {
      @keyframes wt-grow-progress {
        from { transform: scaleX(0); }
        to { transform: scaleX(1); }
      }
      /* Scroll progress hairline (progressive enhancement, compositor-only transform) */
  .wt-scroll-progress {
        animation: wt-grow-progress auto linear both;
        animation-timeline: scroll(root block);
      }
    }
  }

  /* Native modal dialog rules (Modern Web Guidance) */
  dialog#wt-qr-dialog {
    padding: 0;
    border: 1px solid var(--border);
    border-radius: 1rem;
    background: var(--card);
    color: var(--foreground);
    max-width: min(26rem, calc(100vw - 1.5rem));
    width: 100%;
    box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
  }
  dialog#wt-qr-dialog:modal {
    overscroll-behavior: contain;
  }
  dialog#wt-qr-dialog::backdrop {
    overflow: hidden;
    overscroll-behavior: contain;
    background-color: rgba(15, 23, 42, 0.62);
    -webkit-backdrop-filter: blur(3px);
    backdrop-filter: blur(3px);
  }

  @media (pointer: coarse) {
    .wt-part-tab,
    .wt-action-btn,
    .wt-primary-nav-btn {
      min-height: 40px;
    }
    .wt-chapter-pill {
      min-height: 36px;
      padding-left: 0.65rem;
      padding-right: 0.65rem;
    }
  }

  /* Unicode- & IPA-safe monospace stack and semantic Chao tone superscripts */
  #wt-shell .font-mono,
  #wt-shell code,
  #wt-topbar .font-mono,
  #wt-qr-dialog .font-mono,
  .wt1-svg-mono,
  #wt-shell svg text[font-family="monospace"] {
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
"""

_SHELL_JS_TEMPLATE = r"""
(function initWalkthroughShell() {
  const CHAPTERS_BY_PART = __CHAPTERS_JSON__;
  const DEFAULT_PART = __DEFAULT_PART_JSON__;
  const INSPECTOR_HREF = __INSPECTOR_HREF_JSON__;
  const PUBLIC_URL = __PUBLIC_URL_JSON__;

  const prefersReducedMotion = () =>
    Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  const topbar = document.getElementById('wt-topbar');
  const tabPart1 = document.getElementById('wt-tab-part-1');

  function syncTopbarHeight() {
    if (!topbar) return;
    const h = Math.ceil(topbar.getBoundingClientRect().height);
    if (h > 0) {
      document.documentElement.style.setProperty('--wt-topbar-h', h + 'px');
    }
  }
  syncTopbarHeight();
  if (topbar && typeof ResizeObserver === 'function') {
    new ResizeObserver(syncTopbarHeight).observe(topbar);
  } else {
    window.addEventListener('resize', syncTopbarHeight, { passive: true });
  }
  const tabPart2 = document.getElementById('wt-tab-part-2');
  const panelPart1 = document.getElementById('wt-panel-part-1');
  const panelPart2 = document.getElementById('wt-panel-part-2');
  const chapterStrip = document.getElementById('wt-chapter-nav');
  const themeBtn = document.getElementById('wt-theme-btn');
  const qrDialog = document.getElementById('wt-qr-dialog');
  const qrOpenBtns = document.querySelectorAll('[data-wt-open-qr]');
  const copyUrlBtn = document.getElementById('wt-copy-url-btn');
  const copyStatus = document.getElementById('wt-copy-status');

  let activePart = DEFAULT_PART === 'part-2' ? 'part-2' : 'part-1';
  let activeChapterId = '';
  let chapterObserver = null;

  function escHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function currentTheme() {
    const attr = document.documentElement.getAttribute('data-sp-theme');
    if (attr === 'dark' || attr === 'light') return attr;
    return (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
  }

  function syncThemeButton() {
    if (!themeBtn) return;
    const mode = currentTheme();
    const isNarrow = window.innerWidth < 640;
    const nextLabel = mode === 'dark' ? (isNarrow ? '☀' : '☀ Light') : (isNarrow ? '☾' : '☾ Dark');
    themeBtn.textContent = nextLabel;
    themeBtn.setAttribute('aria-label', mode === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  }

  if (themeBtn && typeof window.__setSynthPhyloTheme === 'function') {
    syncThemeButton();
    themeBtn.addEventListener('click', () => {
      const next = currentTheme() === 'dark' ? 'light' : 'dark';
      window.__setSynthPhyloTheme(next);
      syncThemeButton();
    });
    window.addEventListener('themechange', syncThemeButton);
  }

  function centerActivePill(pill) {
    if (!chapterStrip || !pill) return;
    const stripRect = chapterStrip.getBoundingClientRect();
    const pillRect = pill.getBoundingClientRect();
    const delta = (pillRect.left + pillRect.width / 2) - (stripRect.left + stripRect.width / 2);
    if (Math.abs(delta) > 8) {
      chapterStrip.scrollBy({
        left: delta,
        behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      });
    }
  }

  function markActiveChapter(chapterId) {
    if (!chapterStrip || !chapterId || chapterId === activeChapterId) return;
    activeChapterId = chapterId;
    const pills = chapterStrip.querySelectorAll('[data-wt-target-chapter]');
    let matched = null;
    pills.forEach(btn => {
      const isMatch = btn.getAttribute('data-wt-target-chapter') === chapterId;
      if (isMatch) {
        btn.setAttribute('aria-current', 'location');
        matched = btn;
      } else {
        btn.removeAttribute('aria-current');
      }
    });
    if (matched) centerActivePill(matched);
  }

  function observeActivePartChapters() {
    if (chapterObserver) {
      chapterObserver.disconnect();
      chapterObserver = null;
    }
    if (typeof IntersectionObserver !== 'function') return;
    const activePanel = activePart === 'part-2' ? panelPart2 : panelPart1;
    if (!activePanel) return;
    const articles = activePanel.querySelectorAll('[data-wt-chapter]');
    if (!articles.length) return;

    chapterObserver = new IntersectionObserver(
      entries => {
        let bestEntry = null;
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          if (!bestEntry || entry.intersectionRatio > bestEntry.intersectionRatio) {
            bestEntry = entry;
          }
        }
        if (bestEntry && bestEntry.target) {
          const cid = bestEntry.target.getAttribute('data-wt-chapter') || bestEntry.target.id;
          if (cid) markActiveChapter(cid);
        }
      },
      {
        rootMargin: '-18% 0px -58% 0px',
        threshold: [0.05, 0.2, 0.45, 0.75],
      }
    );
    articles.forEach(el => chapterObserver.observe(el));
  }

  function renderChapterPills() {
    if (!chapterStrip) return;
    const chapters = CHAPTERS_BY_PART[activePart] || [];
    activeChapterId = '';
    const prefixLabel = '<span class="wt-chapter-label hidden sm:inline">Jump to:</span>';
    chapterStrip.innerHTML =
      prefixLabel +
      chapters
        .map(
          ch =>
            '<button type="button" class="wt-chapter-pill" data-wt-target-chapter="' +
            escHtml(ch.id) +
            '" title="Jump to Chapter ' +
            escHtml(ch.number) +
            ': ' +
            escHtml(ch.title) +
            '">' +
            '<span class="font-mono text-xs opacity-75">' +
            escHtml(ch.number) +
            '</span>' +
            '<span>' +
            escHtml(ch.short_label) +
            '</span>' +
            '</button>'
        )
        .join('');
    chapterStrip.scrollLeft = 0;

    chapterStrip.querySelectorAll('[data-wt-target-chapter]').forEach(btn => {
      btn.addEventListener('click', () => {
        const cid = btn.getAttribute('data-wt-target-chapter');
        const target = cid ? document.getElementById(cid) : null;
        if (target) {
          markActiveChapter(cid);
          target.scrollIntoView({
            behavior: prefersReducedMotion() ? 'auto' : 'smooth',
            block: 'start',
          });
          if (window.history && typeof window.history.replaceState === 'function') {
            window.history.replaceState(null, '', '#' + cid);
          }
        }
      });
    });

    if (chapters.length) {
      markActiveChapter(chapters[0].id);
    }
    observeActivePartChapters();
  }

  function syncMobileSwipeCues() {
    const wideSvgs = document.querySelectorAll('svg.wt1-svg-wide, svg.wt2-svg-wide');
    wideSvgs.forEach(svg => {
      const scroller = svg.closest('.wt1-svg-scroll, .wt2-svg-scroll');
      if (!scroller || !scroller.parentNode || scroller.dataset.wtZoomWired === '1') return;
      scroller.dataset.wtZoomWired = '1';
      const bar = document.createElement('div');
      bar.className = 'wt-zoom-bar';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'wt-zoom-pill';
      btn.setAttribute('aria-pressed', 'false');
      btn.textContent = '⤢ Zoom 1:1';
      btn.addEventListener('click', () => {
        const zoomed = svg.classList.toggle('wt-svg-zoomed');
        btn.setAttribute('aria-pressed', zoomed ? 'true' : 'false');
        btn.textContent = zoomed ? '⤡ Fit width · ↔ Swipe' : '⤢ Zoom 1:1';
        if (!zoomed) scroller.scrollLeft = 0;
      });
      bar.appendChild(btn);
      scroller.parentNode.insertBefore(bar, scroller);
    });
  }

  function applyPartSelection(part, opts) {
    const options = opts || {};
    const normalized = part === 'part-2' ? 'part-2' : 'part-1';
    activePart = normalized;

    const isPart1 = normalized === 'part-1';
    if (tabPart1) {
      tabPart1.setAttribute('aria-selected', isPart1 ? 'true' : 'false');
      tabPart1.setAttribute('tabindex', isPart1 ? '0' : '-1');
    }
    if (tabPart2) {
      tabPart2.setAttribute('aria-selected', !isPart1 ? 'true' : 'false');
      tabPart2.setAttribute('tabindex', !isPart1 ? '0' : '-1');
    }
    if (panelPart1) panelPart1.hidden = !isPart1;
    if (panelPart2) panelPart2.hidden = isPart1;

    renderChapterPills();
    requestAnimationFrame(syncMobileSwipeCues);

    if (options.updateHash && window.history && typeof window.history.replaceState === 'function') {
      window.history.replaceState(null, '', '#' + normalized);
    }
    if (options.scrollToChapter) {
      const chEl = document.getElementById(options.scrollToChapter);
      if (chEl) {
        markActiveChapter(options.scrollToChapter);
        chEl.scrollIntoView({
          behavior: prefersReducedMotion() ? 'auto' : 'smooth',
          block: 'start',
        });
      }
    } else if (options.scrollTop) {
      window.scrollTo({
        top: 0,
        behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      });
    }
  }

  function switchPart(part, opts) {
    const canTransition =
      typeof document.startViewTransition === 'function' &&
      !prefersReducedMotion() &&
      !(opts && opts.skipTransition);
    if (canTransition && part !== activePart) {
      document.startViewTransition(() => applyPartSelection(part, opts));
    } else {
      applyPartSelection(part, opts);
    }
  }

  // Wire top part tabs + arrow keyboard navigation
  const partTabs = [tabPart1, tabPart2].filter(Boolean);
  partTabs.forEach((tab, idx) => {
    tab.addEventListener('click', () => {
      const targetPart = tab.getAttribute('data-wt-part-tab') || 'part-1';
      switchPart(targetPart, { scrollTop: true, updateHash: true });
    });
    tab.addEventListener('keydown', ev => {
      if (ev.key !== 'ArrowRight' && ev.key !== 'ArrowLeft' && ev.key !== 'Home' && ev.key !== 'End') {
        return;
      }
      ev.preventDefault();
      let nextIdx = idx;
      if (ev.key === 'ArrowRight') nextIdx = (idx + 1) % partTabs.length;
      if (ev.key === 'ArrowLeft') nextIdx = (idx - 1 + partTabs.length) % partTabs.length;
      if (ev.key === 'Home') nextIdx = 0;
      if (ev.key === 'End') nextIdx = partTabs.length - 1;
      const nextTab = partTabs[nextIdx];
      if (nextTab) {
        nextTab.focus();
        const targetPart = nextTab.getAttribute('data-wt-part-tab') || 'part-1';
        switchPart(targetPart, { scrollTop: true, updateHash: true });
      }
    });
  });

  // Delegated cross-part CTA buttons inside Part I, Part II, and Hero banner
  document.addEventListener('click', ev => {
    const navBtn = ev.target && ev.target.closest ? ev.target.closest('[data-wt-nav]') : null;
    if (!navBtn) return;
    const target = navBtn.getAttribute('data-wt-nav');
    if (target === 'part-1' || target === 'part-2') {
      ev.preventDefault();
      switchPart(target, { scrollTop: true, updateHash: true });
    } else if (target === 'inspector') {
      if (INSPECTOR_HREF) {
        window.location.href = INSPECTOR_HREF;
      } else if (qrDialog && typeof qrDialog.showModal === 'function') {
        qrDialog.showModal();
      }
    }
  });

  // QR Modal Dialog + Safari closedby="any" light-dismiss fallback (Modern Web Guidance)
  if (qrDialog) {
    qrOpenBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        if (typeof qrDialog.showModal === 'function') {
          qrDialog.showModal();
        }
      });
    });

    qrDialog.addEventListener('close', () => {
      qrDialog.returnValue = '';
      if (copyStatus) copyStatus.textContent = '';
    });

    if (!('closedBy' in HTMLDialogElement.prototype)) {
      qrDialog.addEventListener('click', event => {
        if (event.target !== qrDialog) return;
        const rect = qrDialog.getBoundingClientRect();
        const inside =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (!inside) qrDialog.close();
      });
    }
  }

  if (copyUrlBtn) {
    copyUrlBtn.addEventListener('click', async () => {
      const targetUrl = PUBLIC_URL || window.location.href;
      try {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
          await navigator.clipboard.writeText(targetUrl);
          if (copyStatus) copyStatus.textContent = 'Copied link to clipboard.';
        } else if (copyStatus) {
          copyStatus.textContent = targetUrl;
        }
      } catch (_) {
        if (copyStatus) copyStatus.textContent = targetUrl;
      }
    });
  }

  function resolveHashState(hashStr, isInitial) {
    const raw = (hashStr || '').replace(/^#/, '').trim();
    if (!raw) {
      if (isInitial) applyPartSelection(activePart, { skipTransition: true });
      return;
    }
    if (raw === 'part-1' || raw === 'harness') {
      applyPartSelection('part-1', { scrollTop: !isInitial, skipTransition: isInitial });
      return;
    }
    if (raw === 'part-2' || raw === 'generator' || raw === 'synthphylo') {
      applyPartSelection('part-2', { scrollTop: !isInitial, skipTransition: isInitial });
      return;
    }
    if (raw.startsWith('wt1-')) {
      applyPartSelection('part-1', { scrollToChapter: raw, skipTransition: true });
      return;
    }
    if (raw.startsWith('wt2-')) {
      applyPartSelection('part-2', { scrollToChapter: raw, skipTransition: true });
      return;
    }
    if (isInitial) {
      applyPartSelection(activePart, { skipTransition: true });
    }
  }

  window.addEventListener('resize', () => requestAnimationFrame(syncMobileSwipeCues), { passive: true });
  window.addEventListener('hashchange', () => resolveHashState(window.location.hash, false));
  resolveHashState(window.location.hash, true);
})();
"""


def render_walkthrough_html(
    *,
    title: str = "Comparative Reconstruction & SynthPhylo v0.4 — Interactive Visual Walkthrough",
    public_url: str = DEFAULT_PUBLIC_WALKTHROUGH_URL,
    inspector_href: str | None = "inspector.html",
    default_part: str = "part-1",
    antigravity_ui: bool = False,
) -> str:
    """Render the unified self-contained 2-walkthrough + Live Explorer HTML document.

    Parameters
    ----------
    title:
        HTML ``<title>`` and page banner title.
    public_url:
        Canonical HTTPS URL encoded into the projector QR code dialog.
    inspector_href:
        Relative or absolute URL to the interactive 8-Family Inspector (e.g. ``"inspector.html"``).
        Pass ``None`` or ``""`` when rendering a single-file side-pane preview without a sibling
        ``inspector.html`` file.
    default_part:
        Initial active tab when no URL hash is present (``"part-1"`` or ``"part-2"``).
    antigravity_ui:
        When ``True``, omits standalone CSS-variable fallback injection and the standalone
        theme toggle button so the document relies strictly on Antigravity's injected tokens.
    """
    if default_part not in ("part-1", "part-2"):
        raise ValueError(f"default_part must be 'part-1' or 'part-2', got {default_part!r}")

    safe_title = html.escape(title, quote=True)
    safe_public_url = html.escape(public_url, quote=True)
    qr_svg = render_qr_svg(
        public_url,
        aria_label=f"QR code linking to {public_url}",
    )

    chapters_map = {
        "part-1": get_part1_chapters(),
        "part-2": get_part2_chapters(),
    }

    part1_html = render_part1_html()
    part2_html = render_part2_html()
    part1_css = render_part1_css()
    part2_css = render_part2_css()
    part1_js = render_part1_js()
    part2_js = render_part2_js()

    fallback_tag = "" if antigravity_ui else f"<script>{_STANDALONE_THEME_FALLBACK_JS}</script>"

    inspector_nav_html = ""
    if inspector_href:
        safe_insp = html.escape(inspector_href, quote=True)
        inspector_nav_html = (
            f'<a id="wt-inspector-link" href="{safe_insp}" class="wt-primary-nav-btn" '
            'title="Open the interactive 8-Family Language Family Inspector">'
            '<span class="sm:hidden">Inspector <span aria-hidden="true">↗</span></span>'
            '<span class="hidden sm:inline">Live 8-Family Inspector <span aria-hidden="true">↗</span></span>'
            "</a>"
            '<span class="wt-nav-divider hidden sm:inline-block" aria-hidden="true"></span>'
        )

    theme_btn_html = (
        ""
        if antigravity_ui
        else '<button type="button" id="wt-theme-btn" class="wt-action-btn" aria-label="Toggle color theme">☾</button>'
    )

    shell_js = (
        _SHELL_JS_TEMPLATE.replace("__CHAPTERS_JSON__", json.dumps(chapters_map, ensure_ascii=False))
        .replace("__DEFAULT_PART_JSON__", json.dumps(default_part))
        .replace("__INSPECTOR_HREF_JSON__", json.dumps(inspector_href or ""))
        .replace("__PUBLIC_URL_JSON__", json.dumps(public_url))
    )

    part1_hidden_attr = "" if default_part == "part-1" else " hidden"
    part2_hidden_attr = "" if default_part == "part-2" else " hidden"
    part1_selected = "true" if default_part == "part-1" else "false"
    part2_selected = "true" if default_part == "part-2" else "false"

    inspector_modal_note = (
        f'<div class="pt-2 border-t border-[var(--card-border)] text-xs text-[var(--muted-foreground)]">'
        f'Direct data explorer: <a href="{html.escape(inspector_href, quote=True)}" class="underline text-[var(--link)] font-medium">Open 8-Family Interactive Inspector ↗</a>'
        f"</div>"
        if inspector_href
        else ""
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
        f"  {fallback_tag}\n"
        '  <style id="wt-combined-css">\n'
        f"{_SHELL_CSS}\n"
        f"{part1_css}\n"
        f"{part2_css}\n"
        "  </style>\n"
        "</head>\n"
        '<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">\n'
        '  <header id="wt-topbar" class="sticky top-0 z-30 border-b border-[var(--border)]">\n'
        '    <div class="max-w-6xl mx-auto">\n'
        '      <div class="flex items-center justify-between gap-1.5 py-1">\n'
        '        <div class="wt-part-tabs" role="tablist" aria-label="Visual Walkthrough Parts">\n'
        f'          <button type="button" role="tab" id="wt-tab-part-1" aria-controls="wt-panel-part-1" aria-selected="{part1_selected}" data-wt-part-tab="part-1" class="wt-part-tab">'
        '<span class="sm:hidden">1. Harness</span>'
        '<span class="hidden sm:inline">Part I · Unsupervised LLM Harness</span>'
        "</button>\n"
        f'          <button type="button" role="tab" id="wt-tab-part-2" aria-controls="wt-panel-part-2" aria-selected="{part2_selected}" data-wt-part-tab="part-2" class="wt-part-tab">'
        '<span class="sm:hidden">2. Conlangs</span>'
        '<span class="hidden sm:inline">Part II · SynthPhylo v0.4 Pipeline</span>'
        "</button>\n"
        "        </div>\n"
        '        <div class="flex items-center gap-1 shrink-0">\n'
        f"          {inspector_nav_html}\n"
        '          <button type="button" id="wt-qr-open-btn" data-wt-open-qr="true" class="wt-action-btn" aria-haspopup="dialog" aria-label="Show scannable QR code" title="Show scannable QR code for phones and laptops">'
        '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
        '<rect x="1.5" y="1.5" width="5" height="5" rx="0.75" stroke="currentColor" stroke-width="1.5"/>'
        '<rect x="9.5" y="1.5" width="5" height="5" rx="0.75" stroke="currentColor" stroke-width="1.5"/>'
        '<rect x="1.5" y="9.5" width="5" height="5" rx="0.75" stroke="currentColor" stroke-width="1.5"/>'
        '<rect x="3.25" y="3.25" width="1.5" height="1.5" fill="currentColor"/>'
        '<rect x="11.25" y="3.25" width="1.5" height="1.5" fill="currentColor"/>'
        '<rect x="3.25" y="11.25" width="1.5" height="1.5" fill="currentColor"/>'
        '<path d="M9.5 9.5h2v2h-2zM12.5 9.5h2v2h-2zM9.5 12.5h2v2h-2zM12.5 12.5h2v2h-2z" fill="currentColor"/>'
        "</svg>"
        '<span class="hidden min-[400px]:inline">QR</span>'
        "</button>\n"
        f"          {theme_btn_html}\n"
        "        </div>\n"
        "      </div>\n"
        '      <nav id="wt-chapter-nav" aria-label="Chapters in active part" class="wt-chapter-strip"></nav>\n'
        "    </div>\n"
        '    <div class="wt-scroll-progress" aria-hidden="true"></div>\n'
        "  </header>\n"
        '  <div id="wt-shell" class="max-w-6xl mx-auto pt-3 sm:pt-5 space-y-4 sm:space-y-6 min-w-0">\n'
        '    <section aria-label="Walkthrough overview" class="wt-hero-strip">\n'
        '      <div class="min-w-0 space-y-0.5">\n'
        '        <h1 class="text-base sm:text-xl font-bold tracking-tight text-[var(--foreground)]">Reconstructing Ancestors &amp; Evolving Synthetic Language Families</h1>\n'
        '        <p class="text-xs sm:text-sm text-[var(--muted-foreground)]">Walk through the unsupervised LLM harness (Part I), how SynthPhylo v0.4 generates zero-leakage families (Part II), or open the live 8-family inspector.</p>\n'
        '      </div>\n'
        '      <span class="wt-interactive-cue">Interactive walkthrough · Click tabs, chips &amp; sliders below</span>\n'
        "    </section>\n"
        f'    <main id="wt-panel-part-1" role="tabpanel" aria-labelledby="wt-tab-part-1" class="min-w-0"{part1_hidden_attr}>\n'
        f"{part1_html}\n"
        "    </main>\n"
        f'    <main id="wt-panel-part-2" role="tabpanel" aria-labelledby="wt-tab-part-2" class="min-w-0"{part2_hidden_attr}>\n'
        f"{part2_html}\n"
        "    </main>\n"
        '    <footer class="pt-6 pb-4 border-t border-[var(--card-border)] flex flex-wrap items-center justify-between gap-3 text-xs text-[var(--muted-foreground)]">\n'
        "      <span>Comparative Reconstruction Workbench &amp; SynthPhylo v0.4 · Interactive Departmental Walkthrough</span>\n"
        '      <div class="flex flex-wrap items-center gap-3">\n'
        '        <button type="button" data-wt-open-qr="true" class="wt-action-btn">Share QR Code</button>\n'
        + (
            f'        <a href="{html.escape(inspector_href, quote=True)}" class="wt-primary-nav-btn">Open 8-Family Inspector <span aria-hidden="true">↗</span></a>\n'
            if inspector_href
            else ""
        )
        + "      </div>\n"
        "    </footer>\n"
        "  </div>\n"
        '  <dialog id="wt-qr-dialog" closedby="any" aria-labelledby="wt-qr-title">\n'
        '    <div class="p-5 sm:p-6 space-y-4 text-center">\n'
        '      <div class="flex items-start justify-between gap-3 text-left">\n'
        "        <div>\n"
        '          <h1 id="wt-qr-title" class="text-base sm:text-lg font-bold text-[var(--foreground)]">Scan to Open on Phone or Laptop</h1>\n'
        '          <p class="text-xs text-[var(--muted-foreground)] mt-0.5">Follow both interactive walkthroughs and explore 8 generated families live.</p>\n'
        "        </div>\n"
        '        <form method="dialog">\n'
        '          <button type="submit" autofocus class="wt-action-btn" aria-label="Close QR code dialog">✕ Close</button>\n'
        "        </form>\n"
        "      </div>\n"
        '      <div class="py-2">\n'
        f"        {qr_svg}\n"
        "      </div>\n"
        '      <div class="space-y-2">\n'
        f'        <a href="{safe_public_url}" class="block font-mono text-xs text-[var(--link)] underline break-all">{safe_public_url}</a>\n'
        '        <div class="flex items-center justify-center gap-2">\n'
        '          <button type="button" id="wt-copy-url-btn" class="wt-action-btn">Copy Link</button>\n'
        "        </div>\n"
        '        <p id="wt-copy-status" role="status" aria-live="polite" class="text-xs text-[var(--success)] min-h-[1rem]"></p>\n'
        "      </div>\n"
        f"      {inspector_modal_note}\n"
        "    </div>\n"
        "  </dialog>\n"
        f"  <script>{part1_js}</script>\n"
        f"  <script>{part2_js}</script>\n"
        f"  <script>{shell_js}</script>\n"
        "</body>\n"
        "</html>\n"
    )


def write_walkthrough_html(
    output_path: Path | str,
    *,
    title: str = "Comparative Reconstruction & SynthPhylo v0.4 — Interactive Visual Walkthrough",
    public_url: str = DEFAULT_PUBLIC_WALKTHROUGH_URL,
    inspector_href: str | None = "inspector.html",
    default_part: str = "part-1",
    antigravity_ui: bool = False,
) -> Path:
    """Render and write the unified interactive visual walkthrough HTML file."""
    html_str = render_walkthrough_html(
        title=title,
        public_url=public_url,
        inspector_href=inspector_href,
        default_part=default_part,
        antigravity_ui=antigravity_ui,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_str, encoding="utf-8")
    return out


__all__ = [
    "DEFAULT_PUBLIC_WALKTHROUGH_URL",
    "render_walkthrough_html",
    "write_walkthrough_html",
]
