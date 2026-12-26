"""Client-side JS renderer fragment for Tab 5 (Side-by-Side Comparative Reconstruction Inspector).

Composed into ``html_renderer._APP_SCRIPT_JS`` so the entire inspector remains a
single self-contained HTML artifact using strictly Python stdlib and semantic CSS
custom properties (zero ``:root``, zero ``--vscode-*`` / ``--app-*``).
"""

from __future__ import annotations

_RECON_TAB_JS = r"""
  // -------------------------------------------------------------------------
  // TAB 5: Side-by-Side Blind Comparative Reconstruction vs. Ground Truth
  // -------------------------------------------------------------------------
  function curRecon(fam) {
    const list = (fam && Array.isArray(fam.reconstructions)) ? fam.reconstructions : [];
    if (!list.length) return null;
    const idx = Math.max(0, Math.min(list.length - 1, Number(state.reconRunIdx || 0)));
    state.reconRunIdx = idx;
    return list[idx];
  }

  function initReconDefaultsForRun(fam, recon) {
    if (!fam || !recon) return;
    const gtBranches = (fam.tree && fam.tree.branches) || [];
    const mBranches = (recon.model_tree && recon.model_tree.branches) || [];
    const firstModelWithRules = mBranches.find(b => Number(b.rule_count || 0) > 0) || mBranches[0] || null;
    state.reconSelectedModelBranch = firstModelWithRules ? firstModelWithRules.id : null;
    if (firstModelWithRules && Array.isArray(firstModelWithRules.matched_true_path) && firstModelWithRules.matched_true_path.length) {
      state.reconSelectedGtBranch = firstModelWithRules.matched_true_path[0];
    } else {
      const firstGtWithRules = gtBranches.find(b => Number(b.rule_count || 0) > 0) || gtBranches[0] || null;
      state.reconSelectedGtBranch = firstGtWithRules ? firstGtWithRules.id : null;
    }
    const concepts = fam.concepts || [];
    if (!concepts.some(c => c.id === state.reconSelectedConceptId)) {
      state.reconSelectedConceptId = concepts.length ? concepts[0].id : null;
    }
  }

  function metricColorVar(val, highCut, midCut, invert) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return 'var(--muted-foreground)';
    const n = Number(val);
    if (invert) {
      if (n <= highCut) return 'var(--success)';
      if (n <= midCut) return 'var(--warning)';
      return 'var(--error)';
    }
    if (n >= highCut) return 'var(--success)';
    if (n >= midCut) return 'var(--warning)';
    return 'var(--error)';
  }

  function statusBadgeHtml(status, featNed, tokNed) {
    if (status === 'exact') {
      return '<span class="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] font-mono font-semibold border border-[var(--success)] text-[var(--success)]" style="background:color-mix(in srgb, var(--success) 10%, transparent);">✓ Exact</span>';
    }
    if (status === 'near') {
      const nedStr = (featNed !== null && featNed !== undefined) ? ('NED ' + fmtNum(featNed, 3)) : ('TokNED ' + fmtNum(tokNed, 2));
      return '<span title="' + esc('Near match (Feature NED=' + fmtNum(featNed, 4) + ', Token NED=' + fmtNum(tokNed, 4) + ')') + '" class="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] font-mono font-semibold border border-[var(--warning)] text-[var(--warning)]" style="background:color-mix(in srgb, var(--warning) 10%, transparent);">≈ Near · ' + esc(nedStr) + '</span>';
    }
    if (status === 'mismatch') {
      const nedStr = (featNed !== null && featNed !== undefined) ? ('NED ' + fmtNum(featNed, 2)) : ('TokNED ' + fmtNum(tokNed, 2));
      return '<span title="' + esc('Mismatch (Feature NED=' + fmtNum(featNed, 4) + ', Token NED=' + fmtNum(tokNed, 4) + ')') + '" class="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] font-mono font-semibold border border-[var(--error)] text-[var(--error)]" style="background:color-mix(in srgb, var(--error) 10%, transparent);">× Mismatch · ' + esc(nedStr) + '</span>';
    }
    if (status === 'unreconstructed') {
      return '<span class="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] font-mono border border-[var(--border)] text-[var(--muted-foreground)]">— Unreconstructed</span>';
    }
    if (status === 'model_only') {
      return '<span class="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] font-mono border border-[var(--chart-3)] text-[var(--chart-3)]">Model clade only</span>';
    }
    if (status === 'gt_only') {
      return '<span class="inline-flex items-center px-1.5 py-0.5 rounded text-[11px] font-mono border border-[var(--border)] text-[var(--muted-foreground)]">GT clade only</span>';
    }
    return '<span class="text-xs text-[var(--muted-foreground)]">—</span>';
  }

  function compactStatusIcon(status) {
    if (status === 'exact') return '<span style="color:var(--success)" title="Exact match">✓</span>';
    if (status === 'near') return '<span style="color:var(--warning)" title="Near match (NED ≤ 0.10)">≈</span>';
    if (status === 'mismatch') return '<span style="color:var(--error)" title="Proto mismatch">×</span>';
    return '<span style="color:var(--muted-foreground)" title="Unreconstructed">—</span>';
  }

  function formatTrueLeafWithBlind(fam, recon, trueId) {
    const t2b = (fam && fam.true_to_blind_leaf_map) || {};
    let blindId = t2b[trueId] || null;
    if (!blindId && recon && Array.isArray(recon.leaf_mapping)) {
      const hit = recon.leaf_mapping.find(m => m.true_id === trueId);
      if (hit) blindId = hit.blind_id;
    }
    if (blindId) return 'True ' + trueId + ' (Blind ' + blindId + ')';
    return trueId;
  }

  function formatBlindLeafWithTrue(recon, blindId) {
    let trueId = (recon && recon.matched_node_map && recon.matched_node_map[blindId]) || null;
    if (!trueId && recon && Array.isArray(recon.leaf_mapping)) {
      const hit = recon.leaf_mapping.find(m => m.blind_id === blindId);
      if (hit) trueId = hit.true_id;
    }
    if (trueId) return 'Blind ' + blindId + ' (True ' + trueId + ')';
    return blindId;
  }

  function buildReconGtTreeSvg(fam, recon) {
    const nodes = (fam.tree && fam.tree.nodes) || [];
    const branches = (fam.tree && fam.tree.branches) || [];
    const leaves = nodes.filter(n => n.is_leaf);
    const nLeaves = Math.max(2, leaves.length);
    const maxT = Math.max(0.1, Number((fam.tree && fam.tree.root_depth_ky) || 1));

    const leafLabels = {};
    let maxLeafChars = 10;
    leaves.forEach(lf => {
      const lbl = formatTrueLeafWithBlind(fam, recon, lf.id);
      leafLabels[lf.id] = lbl;
      if (lbl.length > maxLeafChars) maxLeafChars = lbl.length;
    });

    const W = 640;
    const rowH = Math.max(38, Math.min(52, Math.floor(320 / nLeaves)));
    const rootNode = nodes.find(n => n.is_root) || nodes[0];
    const rootLbl = rootNode ? String(rootNode.id || '') : 'N00';
    const t2mPre = (recon && recon.true_to_model_node_map) || {};
    const rootMatchLbl = (rootNode && t2mPre[rootNode.id]) ? ('↔ ' + t2mPre[rootNode.id]) : '';
    const padL = Math.min(130, Math.max(58, Math.ceil(Math.max(rootLbl.length, rootMatchLbl.length) * 7.2 + 20)));
    const padR = Math.min(210, Math.max(120, Math.ceil(maxLeafChars * 6.9 + 20)));
    const padT = 26, padB = 34;
    const plotW = Math.max(180, W - padL - padR);
    const plotH = Math.max(130, (nLeaves - 1) * rowH);
    const H = padT + plotH + padB;

    const xOf = t => padL + (t / maxT) * plotW;
    const yOf = yOrder => padT + (nLeaves === 1 ? plotH / 2 : (yOrder / (nLeaves - 1)) * plotH);

    const nodeById = {};
    nodes.forEach(n => { nodeById[n.id] = n; });

    const t2m = (recon && recon.true_to_model_node_map) || {};
    const cbp = (recon && recon.compressed_branch_paths) || {};
    const syncedGtSet = new Set(
      (state.reconSelectedModelBranch && Array.isArray(cbp[state.reconSelectedModelBranch]))
        ? cbp[state.reconSelectedModelBranch]
        : []
    );

    const cFg = cssVar('--foreground', '#111');
    const cMuted = cssVar('--muted-foreground', '#666');
    const cBorder = cssVar('--border', '#ccc');
    const cPrimary = cssVar('--primary', '#1d4ed8');
    const cSuccess = cssVar('--success', '#15803d');
    const cWarn = cssVar('--warning', '#b45309');
    const cChart1 = cssVar('--chart-1', '#1d4ed8');
    const cCard = cssVar('--card', '#fff');
    const halo = 'paint-order:stroke;stroke:' + cCard + ';stroke-width:3.5px;stroke-linejoin:round;';

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto min-w-[460px] select-none" role="img" aria-label="Ground-truth ultrametric phylogeny">';

    // Time grid
    const nTicks = 4;
    for (let i = 0; i <= nTicks; i++) {
      const tVal = (maxT * i) / nTicks;
      const x = xOf(tVal).toFixed(1);
      svg += '<line x1="' + x + '" y1="' + (padT - 8) + '" x2="' + x + '" y2="' + (padT + plotH + 8) + '" stroke="' + cBorder + '" stroke-width="1" stroke-dasharray="3 3" opacity="0.5" />';
      svg += '<text x="' + x + '" y="' + (H - 10) + '" text-anchor="middle" font-size="11" fill="' + cMuted + '">' + tVal.toFixed(1) + ' ky</text>';
    }

    // Branches
    branches.forEach(b => {
      const p = nodeById[b.parent_id];
      const c = nodeById[b.child_id];
      if (!p || !c) return;
      const x1 = xOf(b.t_start_ky), y1 = yOf(p.y_order);
      const x2 = xOf(b.t_end_ky), y2 = yOf(c.y_order);
      const isSel = state.reconSelectedGtBranch === b.id;
      const isSynced = syncedGtSet.has(b.id);
      const stroke = isSel ? cPrimary : (isSynced ? cSuccess : cChart1);
      const sw = isSel ? 3.8 : (isSynced ? 3.2 : 2.1);
      const d = 'M ' + x1.toFixed(1) + ' ' + y1.toFixed(1) + ' L ' + x1.toFixed(1) + ' ' + y2.toFixed(1) + ' L ' + x2.toFixed(1) + ' ' + y2.toFixed(1);
      svg += '<g class="sp-branch-grp">';
      svg += '<path d="' + d + '" fill="none" stroke="' + stroke + '" stroke-width="' + sw + '" opacity="' + (isSel || isSynced ? '1' : '0.82') + '" class="sp-branch-vis" />';
      const bTip = 'Click to inspect ' + b.parent_id + ' → ' + b.child_id + ' | ' + fmtNum(b.duration_ky, 2) + ' ky | ' + (b.rule_count || 0) + ' true sound rules';
      svg += '<path data-recon-gt-branch="' + esc(b.id) + '" d="' + d + '" fill="none" stroke="transparent" stroke-width="16" class="cursor-pointer"><title>' + esc(bTip) + '</title></path>';
      svg += '</g>';

      const spanW = x2 - x1;
      if (spanW >= 34) {
        const mx = ((x1 + x2) * 0.5).toFixed(1);
        const rTxt = String(b.rule_count || 0) + 'R · ' + fmtNum(b.duration_ky, 1) + 'ky';
        const lbl = spanW >= 82 ? rTxt : (String(b.rule_count || 0) + 'R');
        svg += '<text x="' + mx + '" y="' + (y2 - 6).toFixed(1) + '" text-anchor="middle" font-size="10.5" fill="' + (isSel ? cPrimary : cMuted) + '" style="' + halo + '" class="pointer-events-none">' + esc(lbl) + '</text>';
      }
    });

    // Nodes
    nodes.forEach(n => {
      const cx = xOf(n.t_end_ky);
      const cy = yOf(n.y_order);
      const matchedModel = t2m[n.id] || null;
      const fill = n.is_leaf ? cChart1 : (matchedModel ? cSuccess : cCard);
      const stroke = n.is_leaf ? cChart1 : (matchedModel ? cSuccess : cWarn);
      const r = n.is_leaf ? 4.8 : 5.5;
      svg += '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="' + r + '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="2"' + (!n.is_leaf && !matchedModel ? ' stroke-dasharray="3 2"' : '') + ' />';
      if (n.is_leaf) {
        const lbl = leafLabels[n.id] || n.id;
        svg += '<text x="' + (cx + 8).toFixed(1) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="start" font-size="11.5" font-weight="600" fill="' + cFg + '" style="' + halo + '">' + esc(lbl) + '</text>';
      } else if (n.is_root) {
        svg += '<text x="' + (cx - 8).toFixed(1) + '" y="' + (cy + 3).toFixed(1) + '" text-anchor="end" font-size="11.5" font-weight="700" fill="' + cFg + '" style="' + halo + '">' + esc(n.id) + '</text>';
        if (matchedModel) {
          svg += '<text x="' + (cx - 8).toFixed(1) + '" y="' + (cy + 15).toFixed(1) + '" text-anchor="end" font-size="10" font-weight="600" fill="' + cSuccess + '" style="' + halo + '">↔ ' + esc(matchedModel) + '</text>';
        }
      } else {
        svg += '<text x="' + (cx - 7).toFixed(1) + '" y="' + (cy - 7).toFixed(1) + '" text-anchor="end" font-size="11" font-weight="700" fill="' + cFg + '" style="' + halo + '">' + esc(n.id) + '</text>';
        const subLbl = matchedModel ? ('↔ ' + matchedModel) : 'Missed split';
        svg += '<text x="' + (cx - 7).toFixed(1) + '" y="' + (cy + 14).toFixed(1) + '" text-anchor="end" font-size="9.5" font-weight="600" fill="' + (matchedModel ? cSuccess : cWarn) + '" style="' + halo + '">' + esc(subLbl) + '</text>';
      }
    });

    svg += '</svg>';
    return svg;
  }

  function buildReconModelTreeSvg(fam, recon) {
    const mtree = (recon && recon.model_tree) || { nodes: [], branches: [], max_cladogram_x: 1 };
    const nodes = mtree.nodes || [];
    const branches = mtree.branches || [];
    const leaves = nodes.filter(n => n.is_leaf);
    const nLeaves = Math.max(2, leaves.length);
    const maxX = Math.max(1, Number(mtree.max_cladogram_x || 1));

    const leafLabels = {};
    let maxLeafChars = 10;
    leaves.forEach(lf => {
      const lbl = formatBlindLeafWithTrue(recon, lf.id);
      leafLabels[lf.id] = lbl;
      if (lbl.length > maxLeafChars) maxLeafChars = lbl.length;
    });

    const W = 640;
    const rowH = Math.max(40, Math.min(54, Math.floor(330 / nLeaves)));
    const rootNode = nodes.find(n => n.is_root) || nodes[0];
    const rootLbl = rootNode ? String(rootNode.id || 'Root') : 'Root';
    const rootSubLbl = (rootNode && rootNode.is_matched) ? ('↔ ' + rootNode.matched_true_id) : 'Unmatched';
    const padL = Math.min(130, Math.max(66, Math.ceil(Math.max(rootLbl.length, rootSubLbl.length) * 7.2 + 20)));
    const padR = Math.min(210, Math.max(120, Math.ceil(maxLeafChars * 6.9 + 20)));
    const padT = 28, padB = 34;
    const plotW = Math.max(180, W - padL - padR);
    const plotH = Math.max(130, (nLeaves - 1) * rowH);
    const H = padT + plotH + padB;

    const xOf = step => padL + (Number(step || 0) / maxX) * plotW;
    const yOf = yOrder => padT + (nLeaves === 1 ? plotH / 2 : (yOrder / (nLeaves - 1)) * plotH);

    const nodeById = {};
    nodes.forEach(n => { nodeById[n.id] = n; });

    const cFg = cssVar('--foreground', '#111');
    const cMuted = cssVar('--muted-foreground', '#666');
    const cBorder = cssVar('--border', '#ccc');
    const cPrimary = cssVar('--primary', '#1d4ed8');
    const cSuccess = cssVar('--success', '#15803d');
    const cWarn = cssVar('--warning', '#b45309');
    const cErr = cssVar('--error', '#b91c1c');
    const cCard = cssVar('--card', '#fff');
    const halo = 'paint-order:stroke;stroke:' + cCard + ';stroke-width:3.5px;stroke-linejoin:round;';

    let svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" class="w-full h-auto min-w-[460px] select-none" role="img" aria-label="Model-reconstructed topological cladogram">';

    // Equal topological step guides
    for (let s = 0; s <= maxX; s++) {
      const x = xOf(s).toFixed(1);
      svg += '<line x1="' + x + '" y1="' + (padT - 8) + '" x2="' + x + '" y2="' + (padT + plotH + 8) + '" stroke="' + cBorder + '" stroke-width="1" stroke-dasharray="2 3" opacity="0.45" />';
      const stepLbl = s === 0 ? 'Root' : (s === maxX ? 'Tips' : ('Step ' + s));
      svg += '<text x="' + x + '" y="' + (H - 10) + '" text-anchor="middle" font-size="10.5" fill="' + cMuted + '">' + esc(stepLbl) + '</text>';
    }

    // Branches
    branches.forEach(b => {
      const p = nodeById[b.parent_id];
      const c = nodeById[b.child_id];
      if (!p || !c) return;
      const x1 = xOf(b.x_start !== undefined ? b.x_start : p.cladogram_x);
      const y1 = yOf(p.y_order);
      const x2 = xOf(b.x_end !== undefined ? b.x_end : c.cladogram_x);
      const y2 = yOf(c.y_order);
      const isSel = state.reconSelectedModelBranch === b.id;
      const hasR07 = Array.isArray(b.r07_findings) && b.r07_findings.length > 0;
      const isMapped = Array.isArray(b.matched_true_path) && b.matched_true_path.length > 0;
      const stroke = isSel ? cPrimary : (hasR07 ? cWarn : (isMapped ? cSuccess : cMuted));
      const sw = isSel ? 3.8 : (Number(b.rule_count || 0) > 0 ? 2.6 : 1.7);
      const d = 'M ' + x1.toFixed(1) + ' ' + y1.toFixed(1) + ' L ' + x1.toFixed(1) + ' ' + y2.toFixed(1) + ' L ' + x2.toFixed(1) + ' ' + y2.toFixed(1);
      svg += '<g class="sp-branch-grp">';
      svg += '<path d="' + d + '" fill="none" stroke="' + stroke + '" stroke-width="' + sw + '"' + (!isMapped && !isSel ? ' stroke-dasharray="5 3"' : '') + ' opacity="' + (isSel ? '1' : '0.88') + '" class="sp-branch-vis" />';

      const tipParts = ['Click to inspect ' + b.parent_id + ' → ' + b.child_id, (b.rule_count || 0) + ' rules'];
      if (isMapped) tipParts.push('True path: ' + b.matched_true_path.join(' + '));
      else tipParts.push('Unmatched edge');
      if (b.forward_exact_rate !== null && b.forward_exact_rate !== undefined) {
        tipParts.push('Exact match rate: ' + pct(b.forward_exact_rate));
      }
      if (hasR07) tipParts.push('R07 advisory flagged');

      svg += '<path data-recon-model-branch="' + esc(b.id) + '" d="' + d + '" fill="none" stroke="transparent" stroke-width="16" class="cursor-pointer"><title>' + esc(tipParts.join(' | ')) + '</title></path>';
      svg += '</g>';

      const spanW = x2 - x1;
      const mx = ((x1 + x2) * 0.5).toFixed(1);
      if (Number(b.rule_count || 0) > 0 || b.forward_exact_rate !== null) {
        const parts = [];
        if (Number(b.rule_count || 0) > 0) parts.push(String(b.rule_count) + 'R');
        if (Number(b.matched_rule_count || 0) > 0) parts.push('✓' + String(b.matched_rule_count));
        if (b.forward_exact_rate !== null && b.forward_exact_rate !== undefined && spanW >= 58) {
          parts.push(Math.round(Number(b.forward_exact_rate) * 100) + '%');
        }
        const lbl = parts.join(' · ');
        if (lbl) {
          const txtCol = isSel ? cPrimary : (hasR07 ? cWarn : cMuted);
          svg += '<text x="' + mx + '" y="' + (y2 - 6).toFixed(1) + '" text-anchor="middle" font-size="10.5" font-weight="' + (hasR07 || isSel ? '600' : '500') + '" fill="' + txtCol + '" style="' + halo + '" class="pointer-events-none">' + esc(lbl) + '</text>';
        }
      }
    });

    // Nodes
    nodes.forEach(n => {
      const cx = xOf(n.cladogram_x);
      const cy = yOf(n.y_order);
      const matched = Boolean(n.is_matched);
      const fill = n.is_leaf ? cPrimary : (matched ? cSuccess : cCard);
      const stroke = n.is_leaf ? cPrimary : (matched ? cSuccess : cWarn);
      const r = n.is_leaf ? 4.8 : 5.8;
      svg += '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="' + r + '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="2"' + (!n.is_leaf && !matched ? ' stroke-dasharray="3 2"' : '') + ' />';

      if (n.is_leaf) {
        const lbl = leafLabels[n.id] || n.id;
        svg += '<text x="' + (cx + 8).toFixed(1) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="start" font-size="11.5" font-weight="600" fill="' + cFg + '" style="' + halo + '">' + esc(lbl) + '</text>';
      } else if (n.is_root) {
        svg += '<text x="' + (cx - 8).toFixed(1) + '" y="' + (cy + 2).toFixed(1) + '" text-anchor="end" font-size="11.5" font-weight="700" fill="' + cFg + '" style="' + halo + '">' + esc(n.id) + '</text>';
        const badge = matched ? ('↔ ' + n.matched_true_id) : 'Unmatched';
        svg += '<text x="' + (cx - 8).toFixed(1) + '" y="' + (cy + 14).toFixed(1) + '" text-anchor="end" font-size="9.5" font-weight="600" fill="' + (matched ? cSuccess : cErr) + '" style="' + halo + '">' + esc(badge) + '</text>';
      } else {
        svg += '<text x="' + (cx - 7).toFixed(1) + '" y="' + (cy - 7).toFixed(1) + '" text-anchor="end" font-size="10.5" font-weight="700" fill="' + cFg + '" style="' + halo + '">' + esc(n.id) + '</text>';
        const badge = matched ? ('↔ ' + n.matched_true_id) : 'Unmatched split';
        svg += '<text x="' + (cx - 7).toFixed(1) + '" y="' + (cy + 14).toFixed(1) + '" text-anchor="end" font-size="9.5" font-weight="600" fill="' + (matched ? cSuccess : cWarn) + '" style="' + halo + '">' + esc(badge) + '</text>';
      }
    });

    svg += '</svg>';
    return svg;
  }

  function renderReconTelemetryAndScorecard(fam, recon) {
    const tel = recon.telemetry || {};
    const sc = recon.scorecard || {};
    const phy = sc.phylogeny || {};
    const pro = sc.proto || {};
    const proAll = pro.overall || {};
    const proRoot = pro.root_only || {};
    const proVal = pro.validated_target || {};
    const rul = sc.rules || {};
    const cm = sc.cognacy_morphology || {};
    const bor = sc.borrowing || {};
    const sub = sc.substance_audit || null;

    // Telemetry chips
    const telPills = [];
    if (tel.run_id) telPills.push(pillHtml('run_id: ' + tel.run_id, 'var(--primary)', 'Solver run identifier'));
    if (tel.turn_count !== null && tel.turn_count !== undefined) telPills.push(pillHtml('turns: ' + tel.turn_count, 'var(--muted-foreground)', 'Total agent turns'));
    if (tel.tool_call_count !== null && tel.tool_call_count !== undefined) telPills.push(pillHtml('tool_calls: ' + tel.tool_call_count, 'var(--muted-foreground)', 'Total workspace tool calls'));
    if (tel.final_rev !== null && tel.final_rev !== undefined) telPills.push(pillHtml('final_rev: ' + tel.final_rev, 'var(--chart-2)', 'Final committed workspace revision'));
    if (tel.compactions_total !== null && tel.compactions_total !== undefined) {
      const cDet = tel.compaction || {};
      const cTip = 'soft=' + (cDet.soft_compaction_count || 0) + ', prespill=' + (cDet.prespill_compaction_count || 0) + ', emergency=' + (cDet.emergency_compaction_count || 0) + (tel.tokens_reclaimed_total ? (', reclaimed=' + tel.tokens_reclaimed_total + ' tokens') : '');
      telPills.push(pillHtml('compactions: ' + tel.compactions_total, 'var(--chart-3)', cTip));
    }
    if (tel.finalized !== null && tel.finalized !== undefined) {
      telPills.push(pillHtml(tel.finalized ? 'finalized ✓' : 'unfinalized', tel.finalized ? 'var(--success)' : 'var(--warning)', 'Whether submission finalized cleanly'));
    }

    const evalBadge = recon.has_eval_report
      ? pillHtml('synthphylo-eval-v2 (' + (recon.eval_regime || 'subtree') + ')', 'var(--success)', 'Scored against official eval_report.json')
      : pillHtml('Direct comparison (no eval_report.json)', 'var(--warning)', 'Pure-Python clade matching & edit-distance fallback');

    // Blind <-> Ground-Truth Leaf Mapping Pills
    const leafMapPills = (recon.leaf_mapping || []).map(m => (
      '<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-xs font-mono border border-[var(--border)] bg-[var(--content)] text-[var(--foreground)]">' +
      '<span class="text-[var(--primary)] font-semibold">Blind ' + esc(m.blind_id) + '</span>' +
      '<span class="text-[var(--muted-foreground)]" aria-hidden="true">→</span>' +
      '<span class="font-semibold">True ' + esc(m.true_id) + '</span>' +
      '</span>'
    )).join('');

    // 6-Axis Scorecard Cards
    const rootExactText = phy.root_exact === true ? '✓ Exact' : (phy.root_exact === false ? ('× d=' + esc(phy.root_distance_edges ?? '?')) : '—');
    const rootExactCol = phy.root_exact === true ? 'var(--success)' : (phy.root_exact === false ? 'var(--error)' : 'var(--muted-foreground)');

    const axisCards = [
      {
        title: '1. Phylogeny',
        accent: metricColorVar(phy.rooted_f1, 0.8, 0.5, false),
        big: 'Rooted ' + pct(phy.rooted_f1),
        lines: [
          'Unrooted F1: ' + pct(phy.unrooted_f1) + (phy.quartets_f1 !== null && phy.quartets_f1 !== undefined ? (' · Q: ' + pct(phy.quartets_f1)) : ''),
          'CID: ' + fmtNum(phy.cid, 3) + ' · Root: <span style="color:' + rootExactCol + ';font-weight:600">' + rootExactText + '</span>',
          'Clades: ' + esc(phy.matched_internal_count ?? '—') + '/' + esc(phy.total_true_internal_count ?? '—') + ' matched'
        ]
      },
      {
        title: '2. Proto-Forms',
        accent: metricColorVar(proAll.raw_exact_rate, 0.5, 0.25, false),
        big: 'RawExact ' + pct(proAll.raw_exact_rate),
        lines: [
          'FeatNED: ' + fmtNum(proAll.feature_ned, 3) + ' · BCubed: ' + pct(proAll.bcubed_f1),
          'Validated: ' + pct(proVal.raw_exact_rate) + ' (NED ' + fmtNum(proVal.feature_ned, 3) + ')',
          'Root Exact: ' + pct(proRoot.raw_exact_rate) + ' (' + esc(proAll.evaluated_count ?? '—') + '/' + esc(proAll.count ?? '—') + ' eval)'
        ]
      },
      {
        title: '3. Rules & Chronology',
        accent: metricColorVar(rul.forward_leaf_exact_rate, 0.8, 0.6, false),
        big: 'Fwd Exact ' + pct(rul.forward_leaf_exact_rate),
        lines: [
          'Rule Ext F1: ' + pct(rul.rule_extension_f1) + ' (' + esc(rul.matched_rule_count ?? 0) + '/' + esc(rul.total_model_rules ?? 0) + ' rules)',
          'Fwd FeatNED: ' + fmtNum(rul.forward_leaf_feature_ned, 3) + ' · TokNED: ' + fmtNum(rul.forward_leaf_token_ned, 3),
          'Order τ-b: ' + (rul.kendall_tau_b !== null && rul.kendall_tau_b !== undefined ? fmtNum(rul.kendall_tau_b, 2) : '—') + ' · Prec: ' + pct(rul.precedence_accuracy)
        ]
      },
      {
        title: '4. Cognacy & Morph.',
        accent: metricColorVar(cm.form_bcubed_f1, 0.85, 0.7, false),
        big: 'BCubed ' + pct(cm.form_bcubed_f1),
        lines: [
          'Span BCubed: ' + pct(cm.span_bcubed_f1),
          'Bounds F1: ' + pct(cm.morpheme_boundary_f1) + ' (exp ' + pct(cm.morpheme_boundary_explicit_f1) + ')',
          'False Emend: ' + pct(cm.orthography_false_emendation_rate) + ' · Typo: ' + pct(cm.typo_recovery_f1)
        ]
      },
      {
        title: '5. Loans & Shifts',
        accent: metricColorVar(cm.cross_concept_shift_f1, 0.4, 0.15, false),
        big: 'Shift ' + pct(cm.cross_concept_shift_f1) + ' · Loan ' + pct(bor.f1),
        lines: [
          'Loans: ' + esc(bor.tp ?? 0) + ' TP · ' + esc(bor.fp ?? 0) + ' FP · ' + esc(bor.fn ?? 0) + ' FN' + (Number(bor.model_suspect_count || 0) > 0 ? (' (+' + esc(bor.model_suspect_count) + ' susp)') : ''),
          'Shifts: ' + esc(cm.cross_concept_shift_tp ?? 0) + ' TP · ' + esc(cm.cross_concept_shift_fp ?? 0) + ' FP · ' + esc(cm.cross_concept_shift_fn ?? 0) + ' FN',
          'Root Cand Recall: ' + pct(cm.root_concept_candidate_recall)
        ]
      },
      {
        title: '6. R07 Substance Audit',
        accent: sub ? (sub.passed ? (Number(sub.advisory_count || 0) > 0 ? 'var(--warning)' : 'var(--success)') : 'var(--error)') : 'var(--border)',
        big: sub ? (sub.passed ? 'PASSED' : 'BLOCKED') : 'No Audit',
        lines: sub
          ? [
              esc(sub.blocking_count) + ' blocking · ' + esc(sub.advisory_count) + ' advisory',
              'rev ' + esc(sub.rev ?? '—') + ' · ' + esc((sub.checks_executed || []).length) + ' checks',
              esc(sub.evaluator_version || 'r07-critic-v2')
            ]
          : ['substance_v2_audit.json not present', 'Edge exact rates computed directly', 'from forward_leaf_predictions']
      }
    ];

    const cardsHtml = axisCards.map(c => (
      '<div class="bg-[var(--content)] border border-[var(--card-border)] rounded-md p-2.5 min-w-0 space-y-1" style="border-top:3px solid ' + c.accent + ';">' +
      '  <div class="text-[11px] font-semibold uppercase tracking-wide text-[var(--muted-foreground)] truncate">' + esc(c.title) + '</div>' +
      '  <div class="text-sm font-mono font-bold tabular-nums text-[var(--foreground)] truncate">' + esc(c.big) + '</div>' +
      '  <div class="space-y-0.5 text-[11px] font-mono tabular-nums text-[var(--muted-foreground)] leading-snug">' +
      c.lines.map(ln => '<div class="truncate" title="' + esc(ln.replace(/<[^>]+>/g, '')) + '">' + ln + '</div>').join('') +
      '  </div>' +
      '</div>'
    )).join('');

    const r07FindingsHtml = (sub && Array.isArray(sub.findings) && sub.findings.length)
      ? '<details class="rounded-md border border-[var(--warning)] bg-[var(--content)] px-3 py-2 text-xs">' +
        '  <summary class="cursor-pointer font-semibold text-[var(--warning)] select-none">R07 Substance Audit Findings (' + esc(sub.findings.length) + ' advisory, ' + esc(sub.blocking_count) + ' blocking)</summary>' +
        '  <div class="mt-2 space-y-1.5">' +
        sub.findings.map(f => {
          const evd = f.evidence || {};
          const ratePill = evd.exact_match_rate !== undefined
            ? pillHtml('exact ' + pct(evd.exact_match_rate) + ' (' + (evd.residual_count ?? '?') + '/' + (evd.evaluated_concept_count ?? '?') + ' res)', 'var(--warning)', 'Forward cascade exact match rate')
            : '';
          return (
            '<div class="p-2 rounded border border-[var(--card-border)] bg-[var(--card)] space-y-1">' +
            '  <div class="flex flex-wrap items-center gap-1.5">' +
            '    <span class="px-1.5 py-0.5 rounded font-mono text-[11px] font-semibold border border-[var(--warning)] text-[var(--warning)]">' + esc(f.severity) + '</span>' +
            '    <span class="font-mono font-semibold text-[var(--foreground)]">' + esc(f.edge_key) + '</span>' +
            '    <span class="font-mono text-[11px] text-[var(--muted-foreground)]">' + esc(f.check_kind) + '</span>' +
            ratePill +
            '  </div>' +
            '  <div class="text-[var(--foreground)]">' + escHtmlWithTones(f.summary) + '</div>' +
            (f.remediation ? '<div class="text-[11px] text-[var(--muted-foreground)]">' + escHtmlWithTones(f.remediation) + '</div>' : '') +
            '</div>'
          );
        }).join('') +
        '  </div>' +
        '</details>'
      : '';

    return (
      '<section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '  <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '    <div class="flex flex-wrap items-center gap-1.5 min-w-0">' +
      '      <span class="text-xs font-semibold text-[var(--foreground)] mr-1">Run Telemetry</span>' +
      telPills.join(' ') +
      '    </div>' +
      '    <div class="flex flex-wrap items-center gap-1.5">' + evalBadge + '</div>' +
      '  </div>' +
      (leafMapPills
        ? '<div class="flex flex-wrap items-center gap-1.5 text-xs">' +
          '  <span class="text-[var(--muted-foreground)] font-medium mr-1">Leaf Mapping:</span>' +
          leafMapPills +
          '</div>'
        : '') +
      '  <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-2">' + cardsHtml + '</div>' +
      r07FindingsHtml +
      '</section>'
    );
  }

  function renderReconTreesAndRules(fam, recon) {
    const gtBranches = (fam.tree && fam.tree.branches) || [];
    const mBranches = (recon.model_tree && recon.model_tree.branches) || [];
    const gtRulesMap = fam.branch_rules || {};
    const mRulesMap = recon.branch_rules || {};

    // Index matched true rules so GT cascade highlights which ones the solver recovered!
    const recoveredByTrueKey = {};
    Object.entries(mRulesMap).forEach(([mbid, rlist]) => {
      (rlist || []).forEach(mr => {
        const mt = mr.matched_true_rule;
        if (mt && mt.true_branch && mt.true_rule_id) {
          recoveredByTrueKey[mt.true_branch + '|' + mt.true_rule_id] = {
            model_branch: mbid,
            model_rule_id: mr.rule_id,
            model_dsl: mr.dsl,
            similarity: mt.similarity
          };
        }
      });
    });

    const gtCascadesHtml = gtBranches.map(b => {
      const rules = gtRulesMap[b.id] || [];
      const isSel = state.reconSelectedGtBranch === b.id;
      const recCount = rules.filter(r => recoveredByTrueKey[b.id + '|' + r.rule_id]).length;
      const rulesRows = rules.length
        ? rules.map(r => {
            const recHit = recoveredByTrueKey[b.id + '|' + r.rule_id];
            const flags = [];
            if (r.merger) flags.push(pillHtml('Merger', 'var(--error)', 'Caused phonological merger'));
            if (r.split) flags.push(pillHtml('Split', 'var(--chart-2)', 'Caused phonological split'));
            if (recHit) flags.push(pillHtml('✓ Matched ' + recHit.model_rule_id + ' (sim ' + fmtNum(recHit.similarity, 2) + ')', 'var(--success)', 'Recovered by model as ' + recHit.model_branch + ':' + recHit.model_rule_id + ' (' + recHit.model_dsl + ')'));
            const ext = r.extension || null;
            if (ext) {
              flags.push(pillHtml(
                String(ext.firing_count) + (Number(ext.firing_count) === 1 ? ' firing' : ' firings') +
                ' (' + String(ext.concept_count) + 'c)',
                'var(--primary)',
                'Exact ground-truth rule firings from truth/rule_extensions.json'
              ));
            }
            const extSamples = (ext && Array.isArray(ext.samples)) ? ext.samples : [];
            const extHtml = extSamples.length
              ? '<div class="flex flex-wrap gap-1 pt-0.5">' + extSamples.map(ex => (
                  '<span class="px-1.5 py-0.5 rounded bg-[var(--content)] border border-[var(--card-border)] font-mono text-[11px] text-[var(--muted-foreground)]">' +
                  esc(ex.concept_id) + ': <span class="text-[var(--foreground)]">' + escHtmlWithTones(ex.before) + ' → ' + escHtmlWithTones(ex.after) + '</span></span>'
                )).join('') + (Number(ext.firing_count || 0) > extSamples.length ? '<span class="text-[11px] font-mono text-[var(--muted-foreground)] self-center">+' + esc(Number(ext.firing_count) - extSamples.length) + ' more</span>' : '') + '</div>'
              : '';
            return (
              '<div class="p-2 rounded border ' + (recHit ? 'border-[var(--success)]' : 'border-[var(--card-border)]') + ' bg-[var(--card)] space-y-1">' +
              '  <div class="flex flex-wrap items-center justify-between gap-1.5">' +
              '    <span class="font-mono text-xs font-semibold text-[var(--foreground)]">#' + esc(r.step_order) + ' · ' + escHtmlWithTones(r.dsl) + '</span>' +
              '    <span class="font-mono text-[11px] text-[var(--muted-foreground)]">t=' + fmtNum(r.time_ky, 2) + ' ky · ' + esc(humanRuleFamily(r.family)) + ' · ' + esc(r.affected) + ' forms</span>' +
              '  </div>' +
              (flags.length ? '<div class="flex flex-wrap gap-1">' + flags.join(' ') + '</div>' : '') +
              extHtml +
              '</div>'
            );
          }).join('')
        : '<div class="text-xs text-[var(--muted-foreground)]">No regular sound laws on this ground-truth branch.</div>';

      return (
        '<details class="rounded border ' + (isSel ? 'border-[var(--primary)] bg-[var(--accent)]' : 'border-[var(--card-border)] bg-[var(--content)]') + ' px-2.5 py-1.5"' + (isSel ? ' open' : '') + '>' +
        '  <summary class="cursor-pointer flex flex-wrap items-center justify-between gap-2 text-xs select-none">' +
        '    <span class="font-mono font-semibold text-[var(--foreground)]">' + esc(b.parent_id + ' → ' + b.child_id) + '</span>' +
        '    <span class="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-[var(--muted-foreground)]">' +
        '      <span>' + esc(rules.length) + ' rules · ' + fmtNum(b.duration_ky, 2) + ' ky</span>' +
        (recCount > 0 ? pillHtml('✓ ' + recCount + ' matched', 'var(--success)', 'Rules matched by solver') : '') +
        '    </span>' +
        '  </summary>' +
        '  <div class="mt-2 space-y-1.5">' + rulesRows + '</div>' +
        '</details>'
      );
    }).join('');

    const modelCascadesHtml = mBranches.map(b => {
      const rules = mRulesMap[b.id] || [];
      const isSel = state.reconSelectedModelBranch === b.id;
      const isMapped = Array.isArray(b.matched_true_path) && b.matched_true_path.length > 0;
      const r07List = Array.isArray(b.r07_findings) ? b.r07_findings : [];
      const rateCol = metricColorVar(b.forward_exact_rate, 0.85, 0.70, false);

      const edgeBadges = [];
      if (isMapped) {
        edgeBadges.push(pillHtml('↔ ' + b.matched_true_path.join(' + '), 'var(--success)', 'Aligned ground-truth branch path'));
      } else {
        edgeBadges.push(pillHtml('Unmatched edge', 'var(--warning)', 'No exact clade-matched path in ground-truth tree'));
      }
      if (b.forward_exact_rate !== null && b.forward_exact_rate !== undefined) {
        edgeBadges.push(pillHtml('Exact ' + pct(b.forward_exact_rate), rateCol, 'Forward cascade exact match rate (' + (b.forward_evaluated_count ?? '?') + ' evaluated)'));
      }
      if (Number(b.matched_rule_count || 0) > 0) {
        edgeBadges.push(pillHtml('✓ ' + b.matched_rule_count + ' matched', 'var(--success)', 'Rules matching ground-truth sound laws'));
      }
      if (r07List.length) {
        edgeBadges.push(pillHtml('R07 advisory', 'var(--warning)', r07List[0].summary));
      }

      const r07Banner = r07List.length
        ? r07List.map(f => (
            '<div class="p-2 rounded border border-[var(--warning)] bg-[var(--card)] text-[11px] text-[var(--warning)]">' +
            '  <strong>R07:</strong> ' + escHtmlWithTones(f.summary) +
            '</div>'
          )).join('')
        : '';

      const rulesRows = rules.length
        ? rules.map(r => {
            const mt = r.matched_true_rule;
            const matchPill = mt
              ? pillHtml('✓ Matches ' + mt.true_branch + ' ' + mt.true_rule_id + ' (sim ' + fmtNum(mt.similarity, 2) + ')', 'var(--success)', mt.true_dsl ? ('True DSL: ' + mt.true_dsl) : 'Matched ground-truth rule')
              : '';
            const exList = Array.isArray(r.examples) ? r.examples : [];
            const exHtml = exList.length
              ? '<div class="flex flex-wrap gap-1 pt-0.5">' + exList.map(ex => (
                  '<span class="px-1.5 py-0.5 rounded bg-[var(--content)] border border-[var(--card-border)] font-mono text-[11px] text-[var(--muted-foreground)]">' +
                  esc(ex.concept_id) + ': <span class="text-[var(--foreground)]">' + escHtmlWithTones(ex.before) + ' → ' + escHtmlWithTones(ex.after) + '</span></span>'
                )).join('') + (Number(r.affected_count || 0) > exList.length ? '<span class="text-[11px] font-mono text-[var(--muted-foreground)] self-center">+' + esc(Number(r.affected_count) - exList.length) + ' more</span>' : '') + '</div>'
              : '';
            return (
              '<div class="p-2 rounded border ' + (mt ? 'border-[var(--success)]' : 'border-[var(--card-border)]') + ' bg-[var(--card)] space-y-1">' +
              '  <div class="flex flex-wrap items-center justify-between gap-1.5">' +
              '    <span class="font-mono text-xs font-semibold text-[var(--foreground)]">' + esc(r.rule_id) + ' (#' + esc(r.step_order) + ') · ' + escHtmlWithTones(r.dsl) + '</span>' +
              '    <span class="font-mono text-[11px] text-[var(--muted-foreground)]">' + esc(r.operation) + ' · ' + esc(r.affected_count) + ' forms</span>' +
              '  </div>' +
              (mt ? '<div class="flex flex-wrap items-center gap-1.5">' + matchPill + (mt.true_dsl ? '<span class="font-mono text-[11px] text-[var(--success)]">GT: ' + escHtmlWithTones(mt.true_dsl) + '</span>' : '') + '</div>' : '') +
              exHtml +
              '</div>'
            );
          }).join('')
        : '<div class="text-xs text-[var(--muted-foreground)]">No sound rules committed on this branch (identity inheritance).</div>';

      return (
        '<details class="rounded border ' + (isSel ? 'border-[var(--primary)] bg-[var(--accent)]' : 'border-[var(--card-border)] bg-[var(--content)]') + ' px-2.5 py-1.5"' + (isSel ? ' open' : '') + '>' +
        '  <summary class="cursor-pointer flex flex-wrap items-center justify-between gap-2 text-xs select-none">' +
        '    <span class="font-mono font-semibold text-[var(--foreground)]">' + esc(b.parent_id + ' → ' + b.child_id) + '</span>' +
        '    <span class="flex flex-wrap items-center gap-1 font-mono text-[11px]">' +
        '      <span class="text-[var(--muted-foreground)]">' + esc(rules.length) + ' rules</span>' +
        edgeBadges.join(' ') +
        '    </span>' +
        '  </summary>' +
        '  <div class="mt-2 space-y-1.5">' + r07Banner + rulesRows + '</div>' +
        '</details>'
      );
    }).join('');

    return (
      '<section class="grid grid-cols-1 lg:grid-cols-2 gap-3 min-w-0">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '    <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '      <div>' +
      '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Ground-Truth Phylogeny &amp; Sound Laws</h2>' +
      '        <p class="text-xs text-[var(--muted-foreground)]">Ultrametric tree (ky); click any branch to inspect historical rules.</p>' +
      '      </div>' +
      '      <span class="font-mono text-xs text-[var(--muted-foreground)]">' + esc((fam.summary && fam.summary.num_rules) || 0) + ' true rules</span>' +
      '    </div>' +
      '    <div class="overflow-x-auto" role="region" tabindex="0" aria-label="Ground-truth phylogeny SVG">' + buildReconGtTreeSvg(fam, recon) + '</div>' +
      '    <div class="space-y-1.5 pt-1">' + gtCascadesHtml + '</div>' +
      '  </div>' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '    <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
      '      <div>' +
      '        <h2 class="text-sm font-semibold text-[var(--foreground)]">Model-Reconstructed Cladogram &amp; Rule Cascades</h2>' +
      '        <p class="text-xs text-[var(--muted-foreground)]">Equal topological depth steps; green = matched clade, dashed amber = unmatched split.</p>' +
      '      </div>' +
      '      <span class="font-mono text-xs text-[var(--muted-foreground)]">' + esc((recon.scorecard && recon.scorecard.rules && recon.scorecard.rules.total_model_rules) || 0) + ' model rules</span>' +
      '    </div>' +
      '    <div class="overflow-x-auto" role="region" tabindex="0" aria-label="Model reconstructed cladogram SVG">' + buildReconModelTreeSvg(fam, recon) + '</div>' +
      '    <div class="space-y-1.5 pt-1">' + modelCascadesHtml + '</div>' +
      '  </div>' +
      '</section>'
    );
  }

  function renderReconConceptInspector(fam, recon) {
    const concepts = fam.concepts || [];
    const compMap = recon.concepts || {};
    const nodeCols = recon.internal_nodes_order || [];
    const matchedCols = nodeCols.filter(nc => nc.kind === 'matched');
    const rootCol = matchedCols.find(nc => nc.is_root) || matchedCols[0] || nodeCols[0] || null;
    const subCol = matchedCols.find(nc => !nc.is_root) || null;

    // Live filter counts
    const counts = { all: concepts.length, exact: 0, near: 0, mismatch: 0, unreconstructed: 0, validated: 0, loans: 0, shifts: 0 };
    concepts.forEach(c => {
      const cc = compMap[c.id];
      if (!cc) return;
      if (cc.has_exact) counts.exact++;
      if (cc.has_near) counts.near++;
      if (cc.has_mismatch) counts.mismatch++;
      if (cc.has_unreconstructed) counts.unreconstructed++;
      if (cc.has_validated_target) counts.validated++;
      if (cc.has_gt_loan || cc.has_model_borrowing) counts.loans++;
      if (cc.has_gt_sem_shift || cc.has_model_sem_shift) counts.shifts++;
    });

    const q = String(state.reconConceptSearch || '').trim().toLowerCase();
    const filtered = concepts.filter(c => {
      const cc = compMap[c.id] || {};
      if (state.reconConceptFilter === 'exact' && !cc.has_exact) return false;
      if (state.reconConceptFilter === 'near' && !cc.has_near) return false;
      if (state.reconConceptFilter === 'mismatch' && !cc.has_mismatch) return false;
      if (state.reconConceptFilter === 'unreconstructed' && !cc.has_unreconstructed) return false;
      if (state.reconConceptFilter === 'validated' && !cc.has_validated_target) return false;
      if (state.reconConceptFilter === 'loans' && !(cc.has_gt_loan || cc.has_model_borrowing)) return false;
      if (state.reconConceptFilter === 'shifts' && !(cc.has_gt_sem_shift || cc.has_model_sem_shift)) return false;

      if (q) {
        const parts = [c.id, c.name || '', c.debug_gloss || '', c.root_etymon_id || ''];
        Object.values(cc.node_comparisons || {}).forEach(nc => {
          if (nc.gt_form) parts.push(nc.gt_form);
          if (nc.model_form) parts.push(nc.model_form);
        });
        Object.values(cc.leaf_annotations || {}).forEach(la => {
          if (la.model_cluster_id) parts.push(la.model_cluster_id);
          if (la.model_borrowing && la.model_borrowing.id) parts.push(la.model_borrowing.id);
        });
        const fNode = (fam.forms && fam.forms[c.id]) || {};
        Object.values(fNode).forEach(flist => {
          (flist || []).forEach(f => { if (f.form) parts.push(f.form); });
        });
        if (!parts.join(' ').toLowerCase().includes(q)) return false;
      }
      return true;
    });

    if (!filtered.some(c => c.id === state.reconSelectedConceptId) && filtered.length) {
      state.reconSelectedConceptId = filtered[0].id;
    }
    const selConcept = filtered.length
      ? (filtered.find(c => c.id === state.reconSelectedConceptId) || filtered[0])
      : null;

    const filterDefs = [
      { id: 'all', label: 'All Concepts (' + counts.all + ')' },
      { id: 'exact', label: 'Exact Proto Match (' + counts.exact + ')' },
      { id: 'near', label: 'Near Match (NED ≤ 0.10) (' + counts.near + ')' },
      { id: 'mismatch', label: 'Proto Mismatch (' + counts.mismatch + ')' },
      { id: 'unreconstructed', label: 'Unreconstructed (' + counts.unreconstructed + ')' },
      { id: 'validated', label: 'Validated Targets (' + counts.validated + ')' },
      { id: 'loans', label: 'Loans (GT or Model b*) (' + counts.loans + ')' },
      { id: 'shifts', label: 'Semantic Shifts (GT or Model s*) (' + counts.shifts + ')' }
    ];

    const filterPillsHtml = filterDefs.map(fd => {
      const act = state.reconConceptFilter === fd.id;
      const cls = act
        ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)] font-semibold'
        : 'bg-[var(--content)] text-[var(--foreground)] border-[var(--border)] hover:bg-[var(--accent)] font-medium';
      return '<button type="button" data-recon-cfilter="' + esc(fd.id) + '" aria-pressed="' + (act ? 'true' : 'false') + '" class="sp-btn shrink-0 px-2.5 py-1 rounded-md border text-xs whitespace-nowrap ' + cls + '">' + esc(fd.label) + '</button>';
    }).join('');

    // Master table rows
    const masterRowsHtml = filtered.map(c => {
      const cc = compMap[c.id] || {};
      const ncs = cc.node_comparisons || {};
      const isSel = selConcept && selConcept.id === c.id;
      const rComp = rootCol ? (ncs[rootCol.key] || {}) : {};
      const sComp = subCol ? (ncs[subCol.key] || {}) : null;

      const flags = [];
      if (cc.has_gt_loan) flags.push('<span class="px-1 rounded text-[10px] font-mono border border-[var(--chart-4)] text-[var(--chart-4)]" title="Ground-truth loan">GT-L</span>');
      if (cc.has_model_borrowing) flags.push('<span class="px-1 rounded text-[10px] font-mono border border-[var(--error)] text-[var(--error)]" title="Model borrowing b*">b*</span>');
      if (cc.has_model_sem_shift) flags.push('<span class="px-1 rounded text-[10px] font-mono border border-[var(--success)] text-[var(--success)]" title="Model semantic shift s*">s*</span>');
      else if (cc.has_gt_sem_shift) flags.push('<span class="px-1 rounded text-[10px] font-mono border border-[var(--warning)] text-[var(--warning)]" title="Ground-truth cross-concept shift">GT-S</span>');

      const rootCell =
        '<div class="font-mono text-xs flex items-center gap-1">' +
        compactStatusIcon(rComp.status) +
        '<span class="text-[var(--muted-foreground)]">*' + escHtmlWithTones(rComp.gt_form || '—') + '</span>' +
        '<span class="text-[var(--muted-foreground)]">/</span>' +
        '<span class="font-semibold text-[var(--foreground)]">' + (rComp.model_form ? ('*' + escHtmlWithTones(rComp.model_form)) : '—') + '</span>' +
        '</div>';

      const subCell = subCol
        ? '<td class="py-1.5 px-2 whitespace-nowrap font-mono text-xs">' +
          compactStatusIcon(sComp && sComp.status) + ' ' +
          '<span class="text-[var(--muted-foreground)]">*' + escHtmlWithTones((sComp && sComp.gt_form) || '—') + '</span>' +
          '<span class="text-[var(--muted-foreground)]">/</span>' +
          '<span class="font-semibold text-[var(--foreground)]">' + (sComp && sComp.model_form ? ('*' + escHtmlWithTones(sComp.model_form)) : '—') + '</span>' +
          '</td>'
        : '';

      const oraTier = rComp.oracle_validity || (sComp && sComp.oracle_validity) || null;
      const oraBadge = oraTier === 'validated_target'
        ? '<span class="text-[11px] font-mono text-[var(--success)]" title="Validated target">✓ Val</span>'
        : (oraTier === 'underdetermined'
            ? '<span class="text-[11px] font-mono text-[var(--error)]" title="Underdetermined">× Und</span>'
            : '<span class="text-[11px] font-mono text-[var(--muted-foreground)]">—</span>');

      return (
        '<tr data-recon-cid="' + esc(c.id) + '" tabindex="0" role="button" aria-label="Inspect concept ' + esc(c.id) + '" class="sp-row-hoverable cursor-pointer ' + (isSel ? 'sp-row-active' : '') + '">' +
        '  <td class="py-1.5 px-2 text-xs font-mono whitespace-nowrap">' +
        '    <span class="font-semibold text-[var(--foreground)]">' + esc(c.id) + '</span>' +
        (flags.length ? ' <span class="inline-flex gap-0.5 ml-1">' + flags.join('') + '</span>' : '') +
        '  </td>' +
        '  <td class="py-1.5 px-2 whitespace-nowrap">' + rootCell + '</td>' +
        subCell +
        '  <td class="py-1.5 px-2 whitespace-nowrap">' + oraBadge + '</td>' +
        '</tr>'
      );
    }).join('');

    // Selected concept detail inspector
    let detailHtml = '<p class="text-xs text-[var(--muted-foreground)]">No concepts match the active filter.</p>';
    if (selConcept) {
      const cid = selConcept.id;
      const cc = compMap[cid] || {};
      const ncs = cc.node_comparisons || {};
      const laMap = cc.leaf_annotations || {};
      const formsByNode = (fam.forms && fam.forms[cid]) || {};
      const leaves = ((fam.tree && fam.tree.nodes) || []).filter(n => n.is_leaf);

      // (1) Node-by-Node Proto-Form Comparison Table
      const protoRowsHtml = nodeCols.map(ncol => {
        const nc = ncs[ncol.key] || {};
        const alignBadge = ncol.kind === 'matched'
          ? pillHtml(ncol.model_node_id + ' ↔ ' + ncol.true_node_id, 'var(--success)', 'Matched internal clade')
          : (ncol.kind === 'model_only'
              ? pillHtml(ncol.model_node_id + ' (Model only)', 'var(--warning)', 'Unmatched clade in model tree')
              : pillHtml(ncol.true_node_id + ' (GT only)', 'var(--muted-foreground)', 'True clade missing from model tree'));

        const gtHtml = nc.gt_form
          ? '<div class="font-mono text-xs font-bold text-[var(--foreground)]">*' + escHtmlWithTones(nc.gt_form) + '</div>' +
            '<div class="font-mono text-[11px] text-[var(--muted-foreground)]">' + escHtmlWithTones((nc.gt_tokens || []).join(' ')) + '</div>'
          : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';

        const modHtml = nc.model_form
          ? '<div class="font-mono text-xs font-bold text-[var(--foreground)]">*' + escHtmlWithTones(nc.model_form) +
            (Number(nc.candidates_count || 0) > 1 ? ' <span class="text-[10px] font-normal text-[var(--muted-foreground)]">(' + esc(nc.candidates_count) + ' cands)</span>' : '') +
            '</div>' +
            '<div class="font-mono text-[11px] text-[var(--muted-foreground)]">' + escHtmlWithTones((nc.model_tokens || []).join(' ')) + '</div>'
          : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';

        const oraHtml = nc.oracle_validity
          ? '<span class="inline-block px-1.5 py-0.5 rounded text-[11px] font-medium border ' +
            (nc.oracle_validity === 'validated_target' ? 'border-[var(--success)] text-[var(--success)]' : (nc.oracle_validity === 'underdetermined' ? 'border-[var(--error)] text-[var(--error)]' : 'border-[var(--warning)] text-[var(--warning)]')) + '">' +
            esc(humanValidityLabel(nc.oracle_validity)) + '</span>'
          : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';

        return (
          '<tr>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap">' + alignBadge + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap">' + gtHtml + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap">' + modHtml + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap">' + statusBadgeHtml(nc.status, nc.feature_ned, nc.token_ned) + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap">' + oraHtml + '</td>' +
          '</tr>'
        );
      }).join('');

      // (2) Attested Tip Forms Across Leaves Table (ordered by Blind ID when mapped)
      const orderedLeaves = leaves.slice().sort((a, b) => {
        const ba = (laMap[a.id] && laMap[a.id].blind_leaf_id) || a.id;
        const bb = (laMap[b.id] && laMap[b.id].blind_leaf_id) || b.id;
        return String(ba).localeCompare(String(bb));
      });

      const tipRowsHtml = orderedLeaves.map(lf => {
        const trueLid = lf.id;
        const la = laMap[trueLid] || {};
        const blindLid = la.blind_leaf_id || trueLid;
        const flist = formsByNode[trueLid] || [];
        const f = flist[0] || null;

        const leafLbl = blindLid !== trueLid
          ? '<span class="font-semibold text-[var(--primary)]">Blind ' + esc(blindLid) + '</span> <span class="text-[var(--muted-foreground)]">(True ' + esc(trueLid) + ')</span>'
          : '<span class="font-semibold text-[var(--foreground)]">' + esc(trueLid) + '</span>';

        const morphHtml = f
          ? '<div class="font-mono text-xs font-bold text-[var(--foreground)]">' + renderFormSurfaceHtml(f, true) + '</div>' +
            '<div class="mt-0.5">' + renderMorphTokens(f.tokens, f.slices, true, f.stressed_token_index, f.secondary_stressed_token_indices) + '</div>' +
            (Array.isArray(la.morpheme_boundaries) && la.morpheme_boundaries.length
              ? '<div class="mt-0.5 font-mono text-[10px] text-[var(--chart-2)]">Model bounds: [' + esc(la.morpheme_boundaries.join(', ')) + ']</div>'
              : '')
          : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';

        const fwdHtml = la.forward_pred_form
          ? '<span class="font-mono text-xs ' + (la.forward_exact === true ? 'text-[var(--success)] font-semibold' : 'text-[var(--warning)]') + '">' +
            (la.forward_exact === true ? '✓ ' : '≠ ') + escHtmlWithTones(la.forward_pred_form) + '</span>'
          : '<span class="text-xs text-[var(--muted-foreground)]">—</span>';

        const gtCog = f ? (f.etymon_id || f.blind_cog_id || '—') : '—';
        const modCog = la.model_cluster_id || '—';
        const cogHtml =
          '<div class="text-[11px] font-mono"><span class="text-[var(--muted-foreground)]">GT:</span> <span class="text-[var(--foreground)]">' + esc(gtCog) + '</span></div>' +
          '<div class="text-[11px] font-mono"><span class="text-[var(--muted-foreground)]">Model:</span> <span class="text-[var(--primary)] font-semibold">' + esc(modCog) + '</span></div>';

        const loanBadges = [];
        if (la.gt_loan) {
          const donorTxt = la.gt_loan.external_substrate
            ? 'external substrate'
            : (la.gt_loan.donor ? (la.gt_loan.donor + (la.gt_loan.donor_blind_id ? (' (Blind ' + la.gt_loan.donor_blind_id + ')') : '')) : 'contact');
          const qualifiers = [];
          if (la.gt_loan.cryptic) qualifiers.push('cryptic');
          if (Number(la.gt_loan.wanderwort_hop || 0) > 0) qualifiers.push('WW #' + la.gt_loan.wanderwort_hop);
          const qStr = qualifiers.length ? (' · ' + qualifiers.join(', ')) : '';
          loanBadges.push(pillHtml('GT Loan: ' + donorTxt + ' → ' + trueLid + qStr, 'var(--chart-4)', 'Ground-truth lexical borrowing'));
        }
        if (la.model_borrowing) {
          const mb = la.model_borrowing;
          const bCol = mb.verdict === 'tp' ? 'var(--success)' : (mb.verdict === 'fp' ? 'var(--error)' : 'var(--warning)');
          const donorDisp = mb.donor ? (mb.donor + (mb.donor_true_id ? ('/True ' + mb.donor_true_id) : '')) : 'unknown';
          const ruleNote = mb.after_rule ? (' after ' + mb.after_rule) : '';
          loanBadges.push(pillHtml('Model ' + mb.id + ': ' + mb.status + ' · ' + donorDisp + ruleNote, bCol, 'Solver borrowing annotation (' + mb.verdict.toUpperCase() + ')'));
        }

        return (
          '<tr>' +
          '  <td class="py-1.5 px-2 text-xs font-mono whitespace-nowrap align-top">' + leafLbl + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap align-top">' + morphHtml + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap align-top">' + fwdHtml + '</td>' +
          '  <td class="py-1.5 px-2 whitespace-nowrap align-top">' + cogHtml + '</td>' +
          '  <td class="py-1.5 px-2 align-top">' + (loanBadges.length ? '<div class="flex flex-wrap gap-1">' + loanBadges.join('') + '</div>' : '<span class="text-xs text-[var(--muted-foreground)]">—</span>') + '</td>' +
          '</tr>'
        );
      }).join('');

      detailHtml =
        '<div class="space-y-3">' +
        '  <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--card-border)]">' +
        '    <div>' +
        '      <span class="text-sm font-mono font-bold text-[var(--foreground)]">' + esc(cid) + '</span>' +
        (selConcept.debug_gloss ? ' <span class="ml-1.5 text-xs text-[var(--muted-foreground)]">(' + esc(selConcept.debug_gloss) + ')</span>' : '') +
        (selConcept.root_etymon_id ? ' <span class="ml-1.5 text-xs font-mono text-[var(--muted-foreground)]">' + esc(selConcept.root_etymon_id) + '</span>' : '') +
        '    </div>' +
        '    <button type="button" data-recon-jump-tab2="' + esc(cid) + '" class="sp-btn px-2.5 py-1 rounded-md border border-[var(--primary)] bg-[var(--content)] hover:bg-[var(--accent)] text-xs font-semibold text-[var(--primary)]">Open in Derivation Trace →</button>' +
        '  </div>' +
        '  <div class="space-y-1.5">' +
        '    <h3 class="text-xs font-semibold uppercase tracking-wide text-[var(--muted-foreground)]">Node-by-Node Proto-Form Comparison</h3>' +
        '    <div class="sp-table-scroll" role="region" tabindex="0" aria-label="Node-by-node proto-form comparison">' +
        '      <table class="sp-sticky-table w-full text-left">' +
        '        <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Node Alignment</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">*Ground-Truth IPA</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">*Reconstructed IPA</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Match Status</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Oracle Tier</th>' +
        '        </tr></thead>' +
        '        <tbody>' + protoRowsHtml + '</tbody>' +
        '      </table>' +
        '    </div>' +
        '  </div>' +
        '  <div class="space-y-1.5">' +
        '    <h3 class="text-xs font-semibold uppercase tracking-wide text-[var(--muted-foreground)]">Attested Tip Forms, Cognate Clusters &amp; Loans</h3>' +
        '    <div class="sp-table-scroll" role="region" tabindex="0" aria-label="Attested tip forms comparison">' +
        '      <table class="sp-sticky-table w-full text-left">' +
        '        <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Leaf</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Attested IPA</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Fwd Pred.</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Cognate Set (GT vs Model)</th>' +
        '          <th class="py-1.5 px-2 whitespace-nowrap">Loans / Borrowings</th>' +
        '        </tr></thead>' +
        '        <tbody>' + tipRowsHtml + '</tbody>' +
        '      </table>' +
        '    </div>' +
        '  </div>' +
        '</div>';
    }

    return (
      '<section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-3 min-w-0">' +
      '  <div class="space-y-2">' +
      '    <div class="flex flex-wrap items-center justify-between gap-2">' +
      '      <h2 class="text-sm font-semibold text-[var(--foreground)]">Concept-by-Concept Lexicon &amp; Proto-Form Inspector</h2>' +
      '      <input id="sp-recon-concept-search" type="search" aria-label="Search reconstruction concepts" value="' + esc(state.reconConceptSearch) + '" placeholder="Search concept, IPA form, cg*, or etymon..." class="w-full sm:w-72 px-2.5 py-1.5 rounded border border-[var(--border)] bg-[var(--content)] text-xs text-[var(--foreground)]" />' +
      '    </div>' +
      '    <div class="sp-hscroll items-center gap-1.5 pb-0.5" role="group" aria-label="Reconstruction concept filters">' + filterPillsHtml + '</div>' +
      '  </div>' +
      '  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3 min-w-0">' +
      '    <div class="lg:col-span-5 bg-[var(--content)] border border-[var(--card-border)] rounded-md p-2 min-w-0">' +
      '      <div class="sp-table-scroll" role="region" tabindex="0" aria-label="Filtered concepts list">' +
      '        <table class="sp-sticky-table sp-has-sticky-col w-full text-left">' +
      '          <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
      '            <th class="py-1.5 px-2 whitespace-nowrap">Concept</th>' +
      '            <th class="py-1.5 px-2 whitespace-nowrap">' + esc(rootCol ? rootCol.label : 'Root') + ' (GT/Mod)</th>' +
      (subCol ? '<th class="py-1.5 px-2 whitespace-nowrap">' + esc(subCol.label) + '</th>' : '') +
      '            <th class="py-1.5 px-2 whitespace-nowrap">Oracle</th>' +
      '          </tr></thead>' +
      '          <tbody>' + (masterRowsHtml || '<tr><td colspan="4" class="py-4 px-2 text-xs text-center text-[var(--muted-foreground)]">No concepts match current filter.</td></tr>') + '</tbody>' +
      '        </table>' +
      '      </div>' +
      '    </div>' +
      '    <div id="sp-recon-concept-detail" class="lg:col-span-7 bg-[var(--content)] border border-[var(--card-border)] rounded-md p-3 min-w-0">' + detailHtml + '</div>' +
      '  </div>' +
      '</section>'
    );
  }

  function renderReconShiftsAndBorrowings(fam, recon) {
    const shComp = recon.semantic_shifts_comparison || { model_shifts: [], gt_shifts: [] };
    const mShifts = shComp.model_shifts || [];
    const gtShifts = shComp.gt_shifts || [];
    const bComp = recon.borrowings_comparison || [];
    const gtLoans = recon.gt_loans || [];

    const modelShiftsHtml = mShifts.length
      ? '<div class="sp-table-scroll" role="region" tabindex="0" aria-label="Submitted semantic shifts">' +
        '<table class="sp-sticky-table w-full text-left">' +
        '  <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">ID</th>' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">Shift Pair</th>' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">Verdict</th>' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">Root Candidates</th>' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">GT Evidence</th>' +
        '  </tr></thead>' +
        '  <tbody>' +
        mShifts.map(s => {
          const isTp = s.verdict === 'tp';
          const vBadge = isTp
            ? pillHtml('TP ✓', 'var(--success)', 'Matches ground-truth cross-concept shift')
            : pillHtml('FP ×', 'var(--error)', 'False positive semantic shift link');
          const candsTxt = (s.root_concept_candidates || []).join(', ') || '—';
          const rootHitPill = s.root_candidate_hit === true
            ? ' ' + pillHtml('✓ Root hit', 'var(--success)', 'GT root concept included in candidates')
            : (s.root_candidate_hit === false ? ' ' + pillHtml('× Root miss', 'var(--warning)', 'GT root concept missed') : '');
          return (
            '<tr class="text-xs">' +
            '  <td class="py-1.5 px-2 font-mono font-semibold text-[var(--foreground)] whitespace-nowrap">' + esc(s.id) + '</td>' +
            '  <td class="py-1.5 px-2 font-mono whitespace-nowrap">' +
            '    <button type="button" data-recon-select-cid="' + esc(s.source_concept_id) + '" class="underline text-[var(--link)] hover:opacity-80">' + esc(s.source_concept_id) + '</button>' +
            '    <span class="mx-1 text-[var(--muted-foreground)]">→</span>' +
            '    <button type="button" data-recon-select-cid="' + esc(s.target_concept_id) + '" class="underline text-[var(--link)] hover:opacity-80">' + esc(s.target_concept_id) + '</button>' +
            '  </td>' +
            '  <td class="py-1.5 px-2 whitespace-nowrap">' + vBadge + '</td>' +
            '  <td class="py-1.5 px-2 font-mono text-[11px] whitespace-nowrap">' + esc(candsTxt) + rootHitPill + '</td>' +
            '  <td class="py-1.5 px-2 text-[11px] text-[var(--muted-foreground)] whitespace-nowrap">' + esc(s.gt_mechanism || 'No GT link') + '</td>' +
            '</tr>'
          );
        }).join('') +
        '  </tbody>' +
        '</table></div>'
      : '<p class="text-xs text-[var(--muted-foreground)]">Solver submitted 0 cross-concept semantic shifts (s*) in this run.</p>';

    const gtShiftsHtml = gtShifts.length
      ? '<details class="rounded border border-[var(--card-border)] bg-[var(--content)] px-2.5 py-2" open>' +
        '  <summary class="cursor-pointer text-xs font-semibold text-[var(--foreground)] select-none">Ground-Truth Colexification &amp; Cross-Concept Shifts (' + esc(gtShifts.length) + ' pairs · ' + esc(gtShifts.filter(g => g.found_by_model).length) + ' detected)</summary>' +
        '  <div class="sp-table-scroll mt-2" role="region" tabindex="0" aria-label="Ground-truth cross-concept semantic shifts">' +
        '    <table class="sp-sticky-table w-full text-left">' +
        '      <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '        <th class="py-1 px-2 whitespace-nowrap">Source → Target</th>' +
        '        <th class="py-1 px-2 whitespace-nowrap">Branch / Mechanism</th>' +
        '        <th class="py-1 px-2 whitespace-nowrap">Model</th>' +
        '      </tr></thead>' +
        '      <tbody>' +
        gtShifts.map(g => (
          '<tr class="text-xs">' +
          '  <td class="py-1 px-2 font-mono whitespace-nowrap">' +
          '    <button type="button" data-recon-select-cid="' + esc(g.source_concept_id) + '" class="underline text-[var(--link)]">' + esc(g.source_concept_id) + '</button>' +
          '    <span class="mx-1 text-[var(--muted-foreground)]">→</span>' +
          '    <button type="button" data-recon-select-cid="' + esc(g.target_concept_id) + '" class="underline text-[var(--link)]">' + esc(g.target_concept_id) + '</button>' +
          '  </td>' +
          '  <td class="py-1 px-2 font-mono text-[11px] text-[var(--muted-foreground)] whitespace-nowrap">' + esc((g.branch_id ? (g.branch_id + ' · ') : '') + g.mechanism) + '</td>' +
          '  <td class="py-1 px-2 whitespace-nowrap">' + (g.found_by_model ? pillHtml('✓ ' + g.matched_model_id, 'var(--success)', 'Detected by solver') : '<span class="text-[11px] font-mono text-[var(--muted-foreground)]">Missed (FN)</span>') + '</td>' +
          '</tr>'
        )).join('') +
        '      </tbody>' +
        '    </table>' +
        '  </div>' +
        '</details>'
      : '<p class="text-xs text-[var(--muted-foreground)]">No ground-truth cross-concept shifts recorded.</p>';

    const modelBorHtml = bComp.length
      ? '<div class="sp-table-scroll" role="region" tabindex="0" aria-label="Submitted borrowings">' +
        '<table class="sp-sticky-table w-full text-left">' +
        '  <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">ID</th>' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">Concept / Leaf</th>' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">Status &amp; Donor</th>' +
        '    <th class="py-1.5 px-2 whitespace-nowrap">Verdict</th>' +
        '  </tr></thead>' +
        '  <tbody>' +
        bComp.map(b => {
          const vCol = b.verdict === 'tp' ? 'var(--success)' : (b.verdict === 'fp' ? 'var(--error)' : 'var(--warning)');
          const vLbl = b.verdict === 'tp' ? 'TP ✓' : (b.verdict === 'fp' ? 'FP ×' : (b.verdict === 'suspect_hit' ? 'Suspect ✓' : 'Suspect ×'));
          const donorDisp = (b.donor || 'unknown') + (b.donor_true_id ? (' (True ' + b.donor_true_id + ')') : '');
          return (
            '<tr class="text-xs">' +
            '  <td class="py-1.5 px-2 font-mono font-semibold text-[var(--foreground)] whitespace-nowrap">' + esc(b.id) + '</td>' +
            '  <td class="py-1.5 px-2 font-mono whitespace-nowrap">' +
            '    <button type="button" data-recon-select-cid="' + esc(b.concept_id) + '" class="underline text-[var(--link)]">' + esc(b.concept_id) + '</button>' +
            '    <span class="ml-1 text-[11px] text-[var(--muted-foreground)]">Blind ' + esc(b.blind_leaf_id) + ' (True ' + esc(b.true_leaf_id) + ') · ' + escHtmlWithTones(b.surface_form) + '</span>' +
            '  </td>' +
            '  <td class="py-1.5 px-2 font-mono text-[11px] whitespace-nowrap">' + esc(b.status + ' ← ' + donorDisp + (b.after_rule ? (' after ' + b.after_rule) : '')) + '</td>' +
            '  <td class="py-1.5 px-2 whitespace-nowrap">' + pillHtml(vLbl, vCol, b.gt_is_loan ? ('GT Loan from ' + (b.gt_donor || 'contact')) : 'Inherited in ground truth') + '</td>' +
            '</tr>'
          );
        }).join('') +
        '  </tbody>' +
        '</table></div>'
      : '<p class="text-xs text-[var(--muted-foreground)]">Solver submitted 0 borrowings or suspects (b*) in this run.</p>';

    const gtLoansHtml = gtLoans.length
      ? '<details class="rounded border border-[var(--card-border)] bg-[var(--content)] px-2.5 py-2" open>' +
        '  <summary class="cursor-pointer text-xs font-semibold text-[var(--foreground)] select-none">Ground-Truth Leaf Loans (' + esc(gtLoans.length) + ' forms · ' + esc(gtLoans.filter(l => l.matched_model_id).length) + ' flagged by model)</summary>' +
        '  <div class="sp-table-scroll mt-2" role="region" tabindex="0" aria-label="Ground-truth leaf loans">' +
        '    <table class="sp-sticky-table w-full text-left">' +
        '      <thead><tr class="text-xs text-[var(--muted-foreground)]">' +
        '        <th class="py-1 px-2 whitespace-nowrap">Concept &amp; Leaf</th>' +
        '        <th class="py-1 px-2 whitespace-nowrap">Form</th>' +
        '        <th class="py-1 px-2 whitespace-nowrap">GT Donor &amp; Stratum</th>' +
        '        <th class="py-1 px-2 whitespace-nowrap">Model</th>' +
        '      </tr></thead>' +
        '      <tbody>' +
        gtLoans.map(l => {
          const stratum = l.external_substrate ? 'external' : (Number(l.wanderwort_hop || 0) > 0 ? ('WW #' + l.wanderwort_hop) : (l.cryptic ? 'cryptic' : 'internal'));
          const donorTxt = l.external_substrate ? 'EXT_SUBSTRATE' : ((l.donor || '—') + (l.donor_blind_id ? (' (Blind ' + l.donor_blind_id + ')') : ''));
          return (
            '<tr class="text-xs">' +
            '  <td class="py-1 px-2 font-mono whitespace-nowrap">' +
            '    <button type="button" data-recon-select-cid="' + esc(l.concept_id) + '" class="underline text-[var(--link)]">' + esc(l.concept_id) + '</button>' +
            '    <span class="ml-1 text-[11px] text-[var(--muted-foreground)]">True ' + esc(l.true_leaf_id) + ' (Blind ' + esc(l.blind_leaf_id) + ')</span>' +
            '  </td>' +
            '  <td class="py-1 px-2 font-mono font-semibold text-[var(--foreground)] whitespace-nowrap">' + escHtmlWithTones(l.surface_form) + '</td>' +
            '  <td class="py-1 px-2 font-mono text-[11px] text-[var(--muted-foreground)] whitespace-nowrap">' + esc(donorTxt + ' · ' + stratum) + '</td>' +
            '  <td class="py-1 px-2 whitespace-nowrap">' + (l.matched_model_id ? pillHtml(l.matched_model_id + ' (' + l.matched_model_status + ')', 'var(--success)', 'Flagged by solver') : '<span class="text-[11px] font-mono text-[var(--muted-foreground)]">Missed (FN)</span>') + '</td>' +
            '</tr>'
          );
        }).join('') +
        '      </tbody>' +
        '    </table>' +
        '  </div>' +
        '</details>'
      : '<p class="text-xs text-[var(--muted-foreground)]">No ground-truth leaf loans recorded.</p>';

    return (
      '<section class="grid grid-cols-1 lg:grid-cols-2 gap-3 min-w-0">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '    <h2 class="text-sm font-semibold text-[var(--foreground)] pb-1.5 border-b border-[var(--card-border)]">Cross-Concept Semantic Shifts Comparison</h2>' +
      modelShiftsHtml +
      gtShiftsHtml +
      '  </div>' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 min-w-0">' +
      '    <h2 class="text-sm font-semibold text-[var(--foreground)] pb-1.5 border-b border-[var(--card-border)]">Borrowings &amp; Loan Quarantine Comparison</h2>' +
      modelBorHtml +
      gtLoansHtml +
      '  </div>' +
      '</section>'
    );
  }

  function renderReconstructionTab(fam) {
    const recons = (fam && Array.isArray(fam.reconstructions)) ? fam.reconstructions : [];
    if (!recons.length) {
      return '<div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 text-xs text-[var(--muted-foreground)]">No solver reconstruction submission attached to this family. Pass <code class="font-mono">--submission &lt;run_dir&gt;</code> to <code class="font-mono">synthphylo inspect</code> to enable side-by-side comparison.</div>';
    }
    const recon = curRecon(fam);
    if (!state.reconSelectedModelBranch && !state.reconSelectedGtBranch) {
      initReconDefaultsForRun(fam, recon);
    }

    const runSelectorHtml = recons.length > 1
      ? '<div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Select reconstruction run">' +
        '  <span class="text-xs font-medium text-[var(--muted-foreground)]">Run:</span>' +
        recons.map((r, idx) => {
          const act = idx === state.reconRunIdx;
          const cls = act
            ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)] font-semibold'
            : 'bg-[var(--content)] text-[var(--foreground)] border-[var(--border)] hover:bg-[var(--accent)] font-medium';
          return '<button type="button" data-recon-run-idx="' + idx + '" aria-pressed="' + (act ? 'true' : 'false') + '" class="sp-btn px-2.5 py-1 rounded-md border text-xs font-mono ' + cls + '">' + esc(r.label || r.submission_id) + '</button>';
        }).join('') +
        '</div>'
      : '<div class="flex flex-wrap items-center gap-1.5 text-xs">' +
        '  <span class="font-semibold text-[var(--foreground)]">Active Submission:</span>' +
        pillHtml(recon.label || recon.submission_id, 'var(--primary)', recon.schema_version || 'synthphylo-submission-v1') +
        '</div>';

    const subViewBtns = [
      { id: 'all', label: 'All Sections' },
      { id: 'trees', label: 'Trees & Rules' },
      { id: 'concepts', label: 'Concept Inspector' },
      { id: 'shifts', label: 'Loans & Shifts' }
    ].map(sv => {
      const act = state.reconSubView === sv.id;
      const cls = act
        ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)] font-semibold'
        : 'bg-[var(--content)] text-[var(--foreground)] border-[var(--border)] hover:bg-[var(--accent)] font-medium';
      return '<button type="button" data-recon-subview="' + esc(sv.id) + '" aria-pressed="' + (act ? 'true' : 'false') + '" class="sp-btn px-2.5 py-1 rounded-md border text-xs ' + cls + '">' + esc(sv.label) + '</button>';
    }).join('');

    const showTrees = state.reconSubView === 'all' || state.reconSubView === 'trees';
    const showConcepts = state.reconSubView === 'all' || state.reconSubView === 'concepts';
    const showShifts = state.reconSubView === 'all' || state.reconSubView === 'shifts';

    return (
      '<div class="space-y-3 min-w-0">' +
      '  <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2 flex flex-wrap items-center justify-between gap-2">' +
      runSelectorHtml +
      '    <div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Reconstruction view focus">' + subViewBtns + '</div>' +
      '  </div>' +
      renderReconTelemetryAndScorecard(fam, recon) +
      (showTrees ? renderReconTreesAndRules(fam, recon) : '') +
      (showConcepts ? renderReconConceptInspector(fam, recon) : '') +
      (showShifts ? renderReconShiftsAndBorrowings(fam, recon) : '') +
      '</div>'
    );
  }

  function wireReconstructionEvents(fam) {
    const recon = curRecon(fam);
    if (!recon) return;

    document.querySelectorAll('[data-recon-run-idx]').forEach(btn => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.getAttribute('data-recon-run-idx'));
        if (!Number.isNaN(idx) && idx !== state.reconRunIdx) {
          state.reconRunIdx = idx;
          initReconDefaultsForRun(fam, curRecon(fam));
          renderContent();
        }
      });
    });

    document.querySelectorAll('[data-recon-subview]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.reconSubView = btn.getAttribute('data-recon-subview') || 'all';
        renderContent();
      });
    });

    document.querySelectorAll('[data-recon-gt-branch]').forEach(el => {
      el.addEventListener('click', () => {
        state.reconSelectedGtBranch = el.getAttribute('data-recon-gt-branch');
        renderContent();
      });
    });

    document.querySelectorAll('[data-recon-model-branch]').forEach(el => {
      el.addEventListener('click', () => {
        const mbid = el.getAttribute('data-recon-model-branch');
        state.reconSelectedModelBranch = mbid;
        const cbp = (recon.compressed_branch_paths && recon.compressed_branch_paths[mbid]) || [];
        if (cbp.length) state.reconSelectedGtBranch = cbp[0];
        renderContent();
      });
    });

    const searchEl = document.getElementById('sp-recon-concept-search');
    if (searchEl) {
      searchEl.addEventListener('input', () => {
        state.reconConceptSearch = searchEl.value;
        renderContent();
        const again = document.getElementById('sp-recon-concept-search');
        if (again) { again.focus(); again.setSelectionRange(again.value.length, again.value.length); }
      });
    }

    document.querySelectorAll('[data-recon-cfilter]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.reconConceptFilter = btn.getAttribute('data-recon-cfilter') || 'all';
        renderContent();
      });
    });

    document.querySelectorAll('[data-recon-cid]').forEach(tr => {
      const pick = () => {
        state.reconSelectedConceptId = tr.getAttribute('data-recon-cid');
        renderContent();
        if (isNarrowViewport()) smoothScrollToId('sp-recon-concept-detail');
      };
      tr.addEventListener('click', pick);
      tr.addEventListener('keydown', ev => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          pick();
        }
      });
    });

    document.querySelectorAll('[data-recon-select-cid]').forEach(btn => {
      btn.addEventListener('click', () => {
        const cid = btn.getAttribute('data-recon-select-cid');
        if (cid) {
          state.reconSelectedConceptId = cid;
          state.reconConceptFilter = 'all';
          state.reconConceptSearch = '';
          if (state.reconSubView === 'shifts') state.reconSubView = 'all';
          renderContent();
          smoothScrollToId('sp-recon-concept-detail');
        }
      });
    });

    document.querySelectorAll('[data-recon-jump-tab2]').forEach(btn => {
      btn.addEventListener('click', () => {
        const cid = btn.getAttribute('data-recon-jump-tab2');
        if (cid) {
          state.selectedConceptId = cid;
          state.conceptFilter = 'all';
          state.conceptSearch = '';
        }
        state.tab = 'concept';
        state.tabUserChanged = true;
        renderAll();
      });
    });
  }
"""

__all__ = ["_RECON_TAB_JS"]
