"""Extract and align blind comparative reconstruction submissions against SynthPhylo truth.

Reads solver run directories or ``synthphylo_submission.json`` files (plus optional
sibling ``eval_report.json``, ``run_summary.json``, and ``substance_v2_audit.json``)
using strictly Python standard-library modules and internal phonology feature helpers
(zero ``matplotlib``, ``PIL``, ``lingpy``, ``scipy``, or ``cognate_reconstruction``
runtime imports).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import itertools
import json
import math
from pathlib import Path
import re
from typing import Any

from conlang_cognate_generation.phonology.features import (
    is_boundary_token,
    token_distance,
)

_NEAR_MATCH_NED_THRESHOLD = 0.10
_MAX_RULE_EXAMPLES = 6


def _round_opt(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _strip_boundaries(tokens: Sequence[str]) -> list[str]:
    return [str(t) for t in tokens if t and not is_boundary_token(str(t))]


def _tokens_to_surface(tokens: Sequence[str]) -> str:
    return "".join(str(t) for t in tokens if t and not is_boundary_token(str(t)))


def _safe_token_distance(tok_a: str, tok_b: str) -> float:
    if tok_a == tok_b:
        return 0.0
    try:
        return float(token_distance(tok_a, tok_b))
    except (KeyError, ValueError):
        return 1.0


def _levenshtein_ned(
    seq_a: Sequence[str],
    seq_b: Sequence[str],
    *,
    weighted: bool = False,
) -> float:
    """Normalized Levenshtein distance in ``[0.0, 1.0]`` (unit or articulatory-feature weighted)."""
    a = [str(x) for x in seq_a]
    b = [str(x) for x in seq_b]
    na, nb = len(a), len(b)
    if na == 0 and nb == 0:
        return 0.0
    denom = max(na, nb)
    prev = [float(j) for j in range(nb + 1)]
    for i in range(1, na + 1):
        curr = [float(i)] + [0.0] * nb
        ai = a[i - 1]
        for j in range(1, nb + 1):
            bj = b[j - 1]
            sub_cost = (0.0 if ai == bj else 1.0) if not weighted else _safe_token_distance(ai, bj)
            curr[j] = min(
                prev[j] + 1.0,
                curr[j - 1] + 1.0,
                prev[j - 1] + sub_cost,
            )
        prev = curr
    return min(1.0, prev[nb] / float(denom))


def _extract_concept_id_from_str(text: str, known_concepts: set[str]) -> str | None:
    if text in known_concepts:
        return text
    m = re.search(r"(CONCEPT_\d+)", text or "")
    if m and m.group(1) in known_concepts:
        return m.group(1)
    for cid in sorted(known_concepts, key=lambda c: (-len(c), c)):
        if cid in (text or ""):
            return cid
    return None


def _strip_family_prefix(concept_id: str, family_id: str) -> str:
    text = str(concept_id or "").strip()
    if family_id and text.startswith(family_id + ":"):
        return text[len(family_id) + 1 :]
    if ":" in text:
        right = text.rsplit(":", 1)[1]
        if right.startswith("CONCEPT_"):
            return right
    return text


def parse_submission_spec(raw_spec: Path | str | tuple[str, Path | str]) -> tuple[str | None, Path]:
    """Parse a CLI or Python submission spec into ``(optional_key_or_label, path)``.

    Accepts:
    - ``Path`` or string path to a run directory or ``synthphylo_submission.json``
    - ``(label, path)`` 2-tuple
    - ``"<family_id_or_label>=<path>"`` string
    """
    if isinstance(raw_spec, tuple) and len(raw_spec) == 2:
        lbl = str(raw_spec[0]).strip() or None
        return lbl, Path(raw_spec[1]).expanduser().resolve()

    if isinstance(raw_spec, Path):
        return None, raw_spec.expanduser().resolve()

    text = str(raw_spec).strip()
    if not text:
        raise ValueError("Empty submission specification")

    direct_path = Path(text).expanduser()
    if direct_path.exists():
        return None, direct_path.resolve()

    if "=" in text:
        prefix, rhs = text.split("=", 1)
        prefix_clean = prefix.strip()
        rhs_clean = rhs.strip()
        if prefix_clean and rhs_clean and "/" not in prefix_clean and "\\" not in prefix_clean:
            return prefix_clean, Path(rhs_clean).expanduser().resolve()

    return None, direct_path.resolve()


def load_submission_artifacts(
    spec_path: Path | str,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    """Load ``synthphylo_submission.json`` plus optional sibling eval, telemetry, and R07 audit JSONs."""
    resolved = Path(spec_path).expanduser().resolve()
    if resolved.is_dir():
        run_dir = resolved
        sub_path = run_dir / "synthphylo_submission.json"
        if not sub_path.is_file():
            raise FileNotFoundError(
                f"Missing synthphylo_submission.json in submission directory: {run_dir}"
            )
    elif resolved.is_file():
        sub_path = resolved
        run_dir = resolved.parent
    else:
        raise FileNotFoundError(f"Submission path not found: {resolved}")

    submission = json.loads(sub_path.read_text(encoding="utf-8"))
    if not isinstance(submission, Mapping):
        raise ValueError(f"Submission JSON must be an object: {sub_path}")

    eval_raw = _load_json_if_exists(run_dir / "eval_report.json")
    run_summary = _load_json_if_exists(run_dir / "run_summary.json")
    substance_audit = _load_json_if_exists(run_dir / "substance_v2_audit.json")

    eval_report: dict[str, Any] | None = None
    eval_benchmark_path: str | None = None
    if isinstance(eval_raw, Mapping):
        if isinstance(eval_raw.get("report"), Mapping):
            eval_report = dict(eval_raw["report"])
            if eval_raw.get("benchmark"):
                eval_benchmark_path = str(eval_raw["benchmark"])
        elif "phylogeny" in eval_raw or "proto_reconstruction" in eval_raw:
            eval_report = dict(eval_raw)

    dataset_id = (
        str(submission.get("dataset_id") or "").strip()
        or str((eval_report or {}).get("dataset_id") or (eval_report or {}).get("family_id") or "").strip()
        or str((run_summary or {}).get("dataset_id") or "").strip()
    )

    inferred_label = (label or "").strip()
    if not inferred_label:
        if resolved.is_dir():
            inferred_label = run_dir.name
        elif sub_path.name == "synthphylo_submission.json" and run_dir.name:
            inferred_label = run_dir.name
        else:
            inferred_label = sub_path.stem
    if not inferred_label:
        inferred_label = str((run_summary or {}).get("run_id") or "submission")

    return {
        "label": inferred_label,
        "dataset_id": dataset_id,
        "submission_path": str(sub_path),
        "run_dir": str(run_dir),
        "eval_benchmark_path": eval_benchmark_path,
        "submission": dict(submission),
        "eval_report": eval_report,
        "run_summary": dict(run_summary) if isinstance(run_summary, Mapping) else None,
        "substance_audit": dict(substance_audit) if isinstance(substance_audit, Mapping) else None,
    }


def _compute_clade_leaf_sets(
    tree: Mapping[str, Any],
    *,
    leaf_remap: Mapping[str, str] | None = None,
) -> tuple[dict[str, frozenset[str]], dict[frozenset[str], str]]:
    """Compute exact descendant leaf sets for every node in a parsed tree dict."""
    nodes = tree.get("nodes") or []
    by_id = {str(n["id"]): n for n in nodes}
    cache: dict[str, frozenset[str]] = {}

    def _leaves(nid: str) -> frozenset[str]:
        if nid in cache:
            return cache[nid]
        node = by_id[nid]
        if node.get("is_leaf"):
            mapped = str(leaf_remap.get(nid, nid)) if leaf_remap else nid
            res = frozenset({mapped})
        else:
            acc: set[str] = set()
            for cid in node.get("children") or ():
                acc.update(_leaves(str(cid)))
            res = frozenset(acc)
        cache[nid] = res
        return res

    leaves_to_node: dict[frozenset[str], str] = {}
    for n in nodes:
        nid = str(n["id"])
        lset = _leaves(nid)
        # Prefer deepest / non-redundant node if unary chains ever occur
        leaves_to_node[lset] = nid
    return cache, leaves_to_node


def _true_ancestor_path(
    anc_id: str,
    desc_id: str,
    true_by_id: Mapping[str, Mapping[str, Any]],
) -> list[str] | None:
    """Return ordered list of true branch IDs ``['A->B', ...]`` from ``anc_id`` down to ``desc_id``."""
    if anc_id == desc_id:
        return []
    path: list[str] = []
    cur = desc_id
    guard = 0
    while cur != anc_id and guard < 200:
        node = true_by_id.get(cur)
        if not node:
            return None
        pid = node.get("parent_id")
        if not pid:
            return None
        path.append(f"{pid}->{cur}")
        cur = str(pid)
        guard += 1
    if cur != anc_id:
        return None
    path.reverse()
    return path


def _assign_cladogram_positions(model_tree: dict[str, Any]) -> None:
    """Assign right-aligned topological ``cladogram_x`` coordinates to a branchless cladogram."""
    nodes = model_tree.get("nodes") or []
    by_id = {str(n["id"]): n for n in nodes}
    heights: dict[str, int] = {}

    def _height(nid: str) -> int:
        if nid in heights:
            return heights[nid]
        node = by_id[nid]
        children = node.get("children") or []
        if not children:
            heights[nid] = 0
            return 0
        h = 1 + max(_height(str(c)) for c in children)
        heights[nid] = h
        return h

    root_id = str(model_tree.get("root_id") or (nodes[0]["id"] if nodes else ""))
    max_x = max(1, _height(root_id)) if root_id in by_id else 1
    for n in nodes:
        nid = str(n["id"])
        h = _height(nid)
        n["subtree_height"] = h
        n["cladogram_x"] = max_x - h

    model_tree["max_cladogram_x"] = max_x
    for b in model_tree.get("branches") or []:
        p = by_id.get(str(b["parent_id"]))
        c = by_id.get(str(b["child_id"]))
        if p and c:
            b["x_start"] = p["cladogram_x"]
            b["x_end"] = c["cladogram_x"]


def _build_gt_cross_concept_shifts(
    family_payload: Mapping[str, Any],
) -> tuple[dict[frozenset[str], set[str]], list[dict[str, Any]]]:
    """Replicate ``synthphylo-eval-v2`` ground-truth cross-concept shift pairs + explicit colex shifts."""
    forms = family_payload.get("forms") or {}
    events = family_payload.get("events") or []
    root_id = str((family_payload.get("tree") or {}).get("root_id") or "N00")

    root_etymon_to_root_concept: dict[str, str] = {}
    for cid, by_node in forms.items():
        for pf in by_node.get(root_id) or ():
            ety = str(pf.get("etymon_id") or "")
            if ety:
                root_etymon_to_root_concept[ety] = str(cid)

    etymon_to_leaf_concepts: dict[str, set[str]] = defaultdict(set)
    for cid, by_node in forms.items():
        for _nid, flist in by_node.items():
            for f in flist:
                if not f.get("is_leaf"):
                    continue
                ety = str(f.get("etymon_id") or "")
                if ety:
                    etymon_to_leaf_concepts[ety].add(str(cid))

    true_shift_pairs: dict[frozenset[str], set[str]] = defaultdict(set)
    for et, cset in etymon_to_leaf_concepts.items():
        if len(cset) >= 2:
            root_c = root_etymon_to_root_concept.get(et)
            for c1, c2 in itertools.combinations(sorted(cset), 2):
                pair = frozenset({c1, c2})
                if root_c is not None:
                    true_shift_pairs[pair].add(root_c)
                else:
                    true_shift_pairs[pair].update({c1, c2})

    gt_explicit_shifts: list[dict[str, Any]] = []
    seen_explicit: set[tuple[str, str, str]] = set()
    for ev in events:
        if str(ev.get("kind") or "").lower() != "semantic_shift":
            continue
        det = ev.get("details") or {}
        mech = str(det.get("mechanism") or det.get("shift_type") or "")
        src_c = str(det.get("source_core_concept_id") or det.get("source_concept_id") or "").strip()
        tgt_c = str(det.get("concept_id") or det.get("target_concept_id") or "").strip()
        if not tgt_c and ev.get("concepts"):
            tgt_c = str(ev["concepts"][0])
        if (
            src_c
            and tgt_c
            and src_c != tgt_c
            and not src_c.startswith("POOL_")
            and not tgt_c.startswith("POOL_")
        ):
            pair = frozenset({src_c, tgt_c})
            true_shift_pairs[pair].add(src_c)
            bid = str(ev.get("branch_id") or "")
            key = (bid, src_c, tgt_c)
            if key not in seen_explicit:
                seen_explicit.add(key)
                mode = str(det.get("colex_mode") or mech or "core_colex_shift")
                gt_explicit_shifts.append(
                    {
                        "source_concept_id": src_c,
                        "target_concept_id": tgt_c,
                        "branch_id": bid,
                        "time_ky": _round_opt(ev.get("time_ky"), 3),
                        "mechanism": mode,
                        "is_explicit_event": True,
                    }
                )

    return true_shift_pairs, gt_explicit_shifts


def extract_reconstruction_payload(
    family_payload: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    *,
    parse_newick_fn: Any,
    submission_id: str,
) -> dict[str, Any]:
    """Align one loaded solver submission against a ground-truth extracted family payload."""
    sub = artifacts["submission"]
    eval_report = artifacts.get("eval_report")
    run_summary = artifacts.get("run_summary")
    substance_audit = artifacts.get("substance_audit")

    family_id = str(family_payload.get("family_id") or "")
    true_tree = family_payload.get("tree") or {}
    true_nodes = true_tree.get("nodes") or []
    true_by_id = {str(n["id"]): n for n in true_nodes}
    true_leaves = [str(n["id"]) for n in true_nodes if n.get("is_leaf")]
    true_internals = [str(n["id"]) for n in true_nodes if not n.get("is_leaf")]
    true_root_id = str(true_tree.get("root_id") or (true_internals[0] if true_internals else "N00"))

    concepts_list = family_payload.get("concepts") or []
    concept_order = [str(c["id"]) for c in concepts_list]
    known_concepts = set(concept_order)
    forms_by_concept = family_payload.get("forms") or {}
    oracle_records = (family_payload.get("oracle") or {}).get("records") or {}
    gt_branch_rules = family_payload.get("branch_rules") or {}

    # 1. Resolve Blind Leaf ID <-> True Leaf ID mapping
    bundle_blind_map = {
        str(k): str(v) for k, v in (family_payload.get("blind_leaf_id_map") or {}).items()
    }
    eval_phy = (eval_report or {}).get("phylogeny") or {}
    eval_matched_map = {
        str(k): str(v) for k, v in (eval_phy.get("matched_node_map") or {}).items()
    }

    inferred_newick = str(sub.get("inferred_newick") or "").strip()
    if inferred_newick:
        model_tree = parse_newick_fn(inferred_newick)
    else:
        # Degenerate fallback: flat star over blind/true leaves
        leaf_ids_fallback = sorted(bundle_blind_map.keys()) if bundle_blind_map else true_leaves
        model_tree = parse_newick_fn("(" + ",".join(leaf_ids_fallback) + ")Root;")
    _assign_cladogram_positions(model_tree)

    model_nodes = model_tree.get("nodes") or []
    model_by_id = {str(n["id"]): n for n in model_nodes}
    model_leaves = [str(n["id"]) for n in model_nodes if n.get("is_leaf")]
    model_internals = [str(n["id"]) for n in model_nodes if not n.get("is_leaf")]
    model_root_id = str(model_tree.get("root_id") or "Root")

    # Build effective blind_leaf -> true_leaf map
    effective_blind_leaf_map: dict[str, str] = {}
    if bundle_blind_map:
        effective_blind_leaf_map.update(bundle_blind_map)
    else:
        for ml in model_leaves:
            if ml in eval_matched_map and eval_matched_map[ml] in set(true_leaves):
                effective_blind_leaf_map[ml] = eval_matched_map[ml]
            elif ml in set(true_leaves):
                effective_blind_leaf_map[ml] = ml
    true_to_blind_leaf = {v: k for k, v in effective_blind_leaf_map.items()}

    # 2. Match internal & leaf nodes (prefer eval_report.matched_node_map, fall back to clade leaf-set bijection)
    true_clade_leaves, true_leaves_to_node = _compute_clade_leaf_sets(true_tree)
    model_clade_leaves, _ = _compute_clade_leaf_sets(model_tree, leaf_remap=effective_blind_leaf_map)

    if eval_matched_map:
        matched_node_map = dict(eval_matched_map)
    else:
        matched_node_map = {}
        for mnid, lset in model_clade_leaves.items():
            tnid = true_leaves_to_node.get(lset)
            if tnid is not None:
                matched_node_map[mnid] = tnid

    # Ensure leaves are in matched_node_map
    for ml in model_leaves:
        if ml not in matched_node_map and ml in effective_blind_leaf_map:
            matched_node_map[ml] = effective_blind_leaf_map[ml]

    # Map true_node_id -> model_node_id (preferring nodes that actually have proto-forms)
    node_proto_forms: dict[str, dict[str, list[str]]] = {}
    for raw_nid, cmap in (sub.get("node_proto_forms") or {}).items():
        nid = str(raw_nid)
        if nid == "Root" and nid not in model_by_id and model_root_id in model_by_id:
            nid = model_root_id
        clean_cmap: dict[str, list[str]] = {}
        for raw_cid, toks in (cmap or {}).items():
            cid = _strip_family_prefix(str(raw_cid), family_id)
            if cid in known_concepts and toks:
                clean_cmap[cid] = [str(t) for t in toks]
        node_proto_forms[nid] = clean_cmap

    node_proto_candidates: dict[str, dict[str, list[list[str]]]] = {}
    for raw_nid, cmap in (sub.get("node_proto_candidates") or {}).items():
        nid = str(raw_nid)
        if nid == "Root" and nid not in model_by_id and model_root_id in model_by_id:
            nid = model_root_id
        clean_cand: dict[str, list[list[str]]] = {}
        for raw_cid, cands in (cmap or {}).items():
            cid = _strip_family_prefix(str(raw_cid), family_id)
            if cid in known_concepts and cands:
                clean_cand[cid] = [[str(t) for t in cand] for cand in cands if cand]
        node_proto_candidates[nid] = clean_cand

    true_to_model_node_map: dict[str, str] = {}
    for mnid, tnid in matched_node_map.items():
        if tnid not in true_to_model_node_map or (
            mnid in node_proto_forms and true_to_model_node_map[tnid] not in node_proto_forms
        ):
            true_to_model_node_map[tnid] = mnid

    # Compressed true branch paths for each model edge
    compressed_branch_paths: dict[str, list[str]] = {}
    raw_cbp = eval_phy.get("compressed_branch_paths")
    if isinstance(raw_cbp, Mapping):
        for k, v in raw_cbp.items():
            compressed_branch_paths[str(k)] = [str(x) for x in (v or ())]
    else:
        for b in model_tree.get("branches") or []:
            p_true = matched_node_map.get(str(b["parent_id"]))
            c_true = matched_node_map.get(str(b["child_id"]))
            if p_true and c_true:
                tpath = _true_ancestor_path(p_true, c_true, true_by_id)
                if tpath is not None:
                    compressed_branch_paths[str(b["id"])] = tpath

    # 3. Index R07 substance audit findings by edge_key
    r07_by_edge: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if isinstance(substance_audit, Mapping):
        for fnd in substance_audit.get("findings") or []:
            ek = str(fnd.get("edge_key") or fnd.get("subject_id") or "")
            if ek:
                r07_by_edge[ek].append(
                    {
                        "check_kind": str(fnd.get("check_kind") or ""),
                        "severity": str(fnd.get("severity") or "advisory"),
                        "summary": str(fnd.get("summary") or ""),
                        "remediation": str(fnd.get("remediation") or ""),
                        "evidence": dict(fnd.get("evidence") or {}),
                    }
                )

    # 4. Forward leaf predictions & per-terminal-edge exact match rate
    forward_leaf_preds: dict[str, dict[str, list[str]]] = {}
    for raw_lid, cmap in (sub.get("forward_leaf_predictions") or {}).items():
        lid = str(raw_lid)
        clean_cmap = {}
        for raw_cid, toks in (cmap or {}).items():
            cid = _strip_family_prefix(str(raw_cid), family_id)
            if cid in known_concepts and toks:
                clean_cmap[cid] = [str(t) for t in toks]
        forward_leaf_preds[lid] = clean_cmap

    leaf_forward_stats: dict[str, dict[str, Any]] = {}
    for blind_lid, pred_map in forward_leaf_preds.items():
        true_lid = effective_blind_leaf_map.get(blind_lid, blind_lid)
        exact_n = 0
        eval_n = 0
        for cid, ptoks in pred_map.items():
            flist = (forms_by_concept.get(cid) or {}).get(true_lid) or []
            if not flist:
                continue
            eval_n += 1
            attested_toks = flist[0].get("tokens") or []
            if _strip_boundaries(ptoks) == _strip_boundaries(attested_toks):
                exact_n += 1
        leaf_forward_stats[blind_lid] = {
            "evaluated": eval_n,
            "exact": exact_n,
            "exact_rate": round(exact_n / float(eval_n), 4) if eval_n > 0 else None,
        }

    # 5. Branch sound rules + eval_report matched_rules linkage
    gt_rule_dsl_by_key: dict[tuple[str, str], str] = {}
    for bid, rlist in gt_branch_rules.items():
        for r in rlist:
            gt_rule_dsl_by_key[(str(bid), str(r.get("rule_id") or ""))] = str(r.get("dsl") or "")

    eval_rc = (eval_report or {}).get("rules_chronology") or {}
    matched_rule_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for mr in eval_rc.get("matched_rules") or []:
        ib = str(mr.get("inferred_branch") or "")
        ir = str(mr.get("inferred_rule_id") or "")
        tb = str(mr.get("true_branch") or "")
        tr = str(mr.get("true_rule_id") or "")
        matched_rule_by_key[(ib, ir)] = {
            "true_branch": tb,
            "true_rule_id": tr,
            "true_dsl": gt_rule_dsl_by_key.get((tb, tr)),
            "true_order": mr.get("true_order"),
            "true_operation": mr.get("true_operation"),
            "similarity": _round_opt(mr.get("similarity"), 3),
            "natural_class_f1": _round_opt(mr.get("natural_class_f1"), 3),
        }

    model_rules_by_branch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_model_rules = 0
    for r in sub.get("branch_rules") or []:
        total_model_rules += 1
        p_id = str(r.get("parent_id") or "")
        c_id = str(r.get("child_id") or "")
        if p_id == "Root" and p_id not in model_by_id and model_root_id in model_by_id:
            p_id = model_root_id
        ek = f"{p_id}->{c_id}"
        rid = str(r.get("rule_id") or f"r{total_model_rules}")
        changes_raw = r.get("affected_form_changes") or []
        examples: list[dict[str, str]] = []
        for ch in changes_raw[:_MAX_RULE_EXAMPLES]:
            examples.append(
                {
                    "concept_id": _strip_family_prefix(str(ch.get("concept_id") or ""), family_id),
                    "before": _tokens_to_surface(ch.get("before_tokens") or ()),
                    "after": _tokens_to_surface(ch.get("after_tokens") or ()),
                }
            )
        mr_info = matched_rule_by_key.get((ek, rid))
        model_rules_by_branch[ek].append(
            {
                "rule_id": rid,
                "step_order": int(r.get("step_order", 0)),
                "operation": str(r.get("operation") or "substitute"),
                "dsl": str(r.get("dsl") or ""),
                "target_symbols": [str(x) for x in (r.get("target_symbols") or ())],
                "output_symbols": [str(x) for x in (r.get("output_symbols") or ())],
                "referenced_class_ids": [str(x) for x in (r.get("referenced_class_ids") or ())],
                "affected_count": len(changes_raw),
                "examples": examples,
                "matched_true_rule": mr_info,
            }
        )
    for ek in model_rules_by_branch:
        model_rules_by_branch[ek].sort(key=lambda item: (item["step_order"], item["rule_id"]))

    # Annotate model_tree nodes and branches
    for n in model_nodes:
        nid = str(n["id"])
        tnid = matched_node_map.get(nid)
        n["matched_true_id"] = tnid
        n["is_matched"] = tnid is not None
        if n.get("is_leaf"):
            n["true_leaf_id"] = effective_blind_leaf_map.get(nid, tnid or nid)
        else:
            n["proto_count"] = len(node_proto_forms.get(nid) or {})

    for b in model_tree.get("branches") or []:
        bid = str(b["id"])
        cid = str(b["child_id"])
        b_rules = model_rules_by_branch.get(bid, [])
        b["rule_count"] = len(b_rules)
        b["matched_rule_count"] = sum(1 for r in b_rules if r.get("matched_true_rule"))
        b["matched_true_path"] = compressed_branch_paths.get(bid)
        edge_r07 = r07_by_edge.get(bid, [])
        b["r07_findings"] = edge_r07
        # Edge exact_match_rate: prefer R07 evidence if present, else terminal forward_leaf_predictions rate
        r07_rate = None
        r07_eval = None
        r07_res = None
        for fnd in edge_r07:
            evd = fnd.get("evidence") or {}
            if evd.get("exact_match_rate") is not None:
                r07_rate = _round_opt(evd.get("exact_match_rate"), 4)
                r07_eval = evd.get("evaluated_concept_count")
                r07_res = evd.get("residual_count")
                break
        fwd_st = leaf_forward_stats.get(cid) if b.get("is_terminal") else None
        b["r07_exact_match_rate"] = r07_rate
        b["r07_residual_count"] = r07_res
        b["r07_evaluated_count"] = r07_eval
        b["forward_exact_rate"] = (
            r07_rate if r07_rate is not None else (fwd_st["exact_rate"] if fwd_st else None)
        )
        b["forward_evaluated_count"] = (
            r07_eval if r07_eval is not None else (fwd_st["evaluated"] if fwd_st else None)
        )

    model_tree["root_ambiguity_declared"] = bool(sub.get("root_ambiguity_declared", False))

    # 6. Index cognate clusters, morpheme boundaries, borrowings, and GT loans
    form_to_model_cluster: dict[str, str] = {}
    for cg_id, fids in (sub.get("cognate_clusters") or {}).items():
        for fid in fids or ():
            form_to_model_cluster[str(fid)] = str(cg_id)

    model_morpheme_bounds: dict[str, list[int]] = {
        str(fid): [int(p) for p in (pos_list or ())]
        for fid, pos_list in (sub.get("morpheme_boundaries") or {}).items()
    }

    # Index GT leaf forms by blind form_id and by (true_leaf_id, concept_id)
    gt_leaf_by_blind_fid: dict[str, tuple[str, str, Mapping[str, Any]]] = {}
    gt_loans_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    events_by_id: dict[str, Mapping[str, Any]] = {
        str(e["event_id"]): e for e in (family_payload.get("events") or []) if e.get("event_id")
    }
    for cid in concept_order:
        by_node = forms_by_concept.get(cid) or {}
        for nid, flist in by_node.items():
            for f in flist:
                if not f.get("is_leaf"):
                    continue
                bfid = str(f.get("form_id") or "")
                gt_leaf_by_blind_fid[bfid] = (cid, nid, f)
                if "LOAN" in (f.get("badges") or ()):
                    loan_eid = str(f.get("loan_event_id") or "")
                    ev_rec = events_by_id.get(loan_eid) if loan_eid else None
                    ev_det = (ev_rec.get("details") or {}) if ev_rec else {}
                    donor = (
                        f.get("loan_donor_node_id")
                        or (ev_rec.get("donor_node_id") if ev_rec else None)
                    )
                    gt_loans_by_key[(cid, nid)] = {
                        "is_loan": True,
                        "event_id": loan_eid or None,
                        "donor": str(donor) if donor else None,
                        "donor_blind_id": true_to_blind_leaf.get(str(donor)) if donor else None,
                        "recipient_true_id": nid,
                        "recipient_blind_id": true_to_blind_leaf.get(nid, nid),
                        "cryptic": bool(ev_det.get("is_cryptic", False)),
                        "external_substrate": bool(ev_det.get("is_external_substrate", False)),
                        "wanderwort_hop": int(f.get("wanderwort_hop") or ev_det.get("wanderwort_hop") or 0),
                    }

    # Model borrowings (b1..bK)
    borrowings_by_blind_fid: dict[str, dict[str, Any]] = {}
    borrowings_comparison: list[dict[str, Any]] = []
    model_borrowed_count = 0
    model_suspect_count = 0
    model_borrowing_concepts: set[str] = set()
    for idx, br in enumerate(sub.get("borrowings") or (), start=1):
        bid = str(br.get("id") or br.get("borrowing_id") or f"b{idx}")
        fid = str(br.get("form_id") or "")
        status = str(br.get("status") or "borrowed").lower()
        if status == "borrowed":
            model_borrowed_count += 1
        else:
            model_suspect_count += 1
        donor_raw = br.get("donor")
        donor_str = str(donor_raw) if donor_raw not in (None, "") else None
        donor_true = effective_blind_leaf_map.get(donor_str) if donor_str else None
        hit = gt_leaf_by_blind_fid.get(fid)
        if hit:
            cid, true_lid, f_obj = hit
            blind_lid = str(f_obj.get("blind_node_id") or true_to_blind_leaf.get(true_lid, true_lid))
            surface = str(f_obj.get("form") or "")
        else:
            cid = _extract_concept_id_from_str(fid, known_concepts) or ""
            m_lid = re.match(r"^F_(L\d+)_", fid)
            blind_lid = m_lid.group(1) if m_lid else ""
            true_lid = effective_blind_leaf_map.get(blind_lid, blind_lid)
            surface = ""
        if cid:
            model_borrowing_concepts.add(cid)
        gt_loan = gt_loans_by_key.get((cid, true_lid))
        gt_is_loan = bool(gt_loan)
        if status == "borrowed":
            verdict = "tp" if gt_is_loan else "fp"
        else:
            verdict = "suspect_hit" if gt_is_loan else "suspect_miss"

        b_rec = {
            "id": bid,
            "form_id": fid,
            "concept_id": cid,
            "blind_leaf_id": blind_lid,
            "true_leaf_id": true_lid,
            "surface_form": surface,
            "status": status,
            "donor": donor_str,
            "donor_true_id": donor_true,
            "after_rule": br.get("after_rule"),
            "before_rule": br.get("before_rule"),
            "stratum_label": br.get("stratum_label"),
            "gt_is_loan": gt_is_loan,
            "gt_donor": gt_loan.get("donor") if gt_loan else None,
            "verdict": verdict,
        }
        borrowings_by_blind_fid[fid] = b_rec
        borrowings_comparison.append(b_rec)

    # GT leaf loans list for side-by-side borrowing audit
    gt_loans_flat: list[dict[str, Any]] = []
    for (cid, true_lid), gtl in sorted(gt_loans_by_key.items()):
        flist = (forms_by_concept.get(cid) or {}).get(true_lid) or []
        bfid = str(flist[0].get("form_id") or "") if flist else ""
        surf = str(flist[0].get("form") or "") if flist else ""
        matched_b = borrowings_by_blind_fid.get(bfid)
        gt_loans_flat.append(
            {
                "concept_id": cid,
                "true_leaf_id": true_lid,
                "blind_leaf_id": gtl["recipient_blind_id"],
                "form_id": bfid,
                "surface_form": surf,
                "donor": gtl.get("donor"),
                "donor_blind_id": gtl.get("donor_blind_id"),
                "cryptic": gtl.get("cryptic", False),
                "external_substrate": gtl.get("external_substrate", False),
                "wanderwort_hop": gtl.get("wanderwort_hop", 0),
                "matched_model_id": matched_b["id"] if matched_b else None,
                "matched_model_status": matched_b["status"] if matched_b else None,
            }
        )

    # 7. Cross-concept semantic shifts comparison (s1..sK vs GT)
    true_shift_pairs, gt_explicit_shifts = _build_gt_cross_concept_shifts(family_payload)
    explicit_by_pair: dict[frozenset[str], dict[str, Any]] = {}
    for gts in gt_explicit_shifts:
        explicit_by_pair[frozenset({gts["source_concept_id"], gts["target_concept_id"]})] = gts

    model_shifts_out: list[dict[str, Any]] = []
    model_shift_by_pair: dict[frozenset[str], str] = {}
    model_shift_concepts: set[str] = set()
    for idx, sh in enumerate(sub.get("semantic_shifts") or (), start=1):
        sid = str(sh.get("id") or sh.get("shift_id") or f"s{idx}")
        src_c = _strip_family_prefix(str(sh.get("source_concept_id") or ""), family_id)
        tgt_c = _strip_family_prefix(str(sh.get("target_concept_id") or ""), family_id)
        pref_root = (
            _strip_family_prefix(str(sh.get("preferred_root_concept_id") or ""), family_id)
            if sh.get("preferred_root_concept_id")
            else None
        )
        root_cands = [
            _strip_family_prefix(str(c), family_id)
            for c in (sh.get("root_concept_candidates") or ())
            if c
        ]
        linked_fids = [str(f) for f in (sh.get("linked_form_ids") or ())]
        if src_c:
            model_shift_concepts.add(src_c)
        if tgt_c:
            model_shift_concepts.add(tgt_c)
        pair = frozenset({src_c, tgt_c})
        if src_c and tgt_c and src_c != tgt_c:
            model_shift_by_pair[pair] = sid
        is_tp = pair in true_shift_pairs
        gt_roots = sorted(true_shift_pairs.get(pair, set()))
        cand_set = set(root_cands)
        if pref_root:
            cand_set.add(pref_root)
        root_hit = bool(cand_set & set(gt_roots)) if is_tp else None
        exp_info = explicit_by_pair.get(pair)
        gt_mech = (
            f"core_colex_shift ({exp_info['mechanism']})"
            if exp_info
            else ("shared_etymon" if is_tp else None)
        )
        model_shifts_out.append(
            {
                "id": sid,
                "source_concept_id": src_c,
                "target_concept_id": tgt_c,
                "preferred_root_concept_id": pref_root,
                "root_concept_candidates": root_cands,
                "linked_form_ids": linked_fids,
                "verdict": "tp" if is_tp else "fp",
                "gt_root_concepts": gt_roots,
                "root_candidate_hit": root_hit,
                "gt_mechanism": gt_mech,
            }
        )

    gt_shifts_out: list[dict[str, Any]] = []
    gt_shift_concepts: set[str] = set()
    covered_gt_pairs: set[frozenset[str]] = set()
    for gts in gt_explicit_shifts:
        pair = frozenset({gts["source_concept_id"], gts["target_concept_id"]})
        covered_gt_pairs.add(pair)
        gt_shift_concepts.add(gts["source_concept_id"])
        gt_shift_concepts.add(gts["target_concept_id"])
        mid = model_shift_by_pair.get(pair)
        gt_shifts_out.append(
            {
                "source_concept_id": gts["source_concept_id"],
                "target_concept_id": gts["target_concept_id"],
                "branch_id": gts["branch_id"],
                "mechanism": gts["mechanism"],
                "gt_root_concepts": sorted(true_shift_pairs.get(pair, {gts["source_concept_id"]})),
                "found_by_model": mid is not None,
                "matched_model_id": mid,
            }
        )
    # Include any additional shared-etymon cross-concept pairs (marking them cleanly)
    for pair in sorted(true_shift_pairs.keys(), key=lambda p: sorted(p)):
        if pair in covered_gt_pairs:
            continue
        c1, c2 = sorted(pair)
        gt_roots = sorted(true_shift_pairs[pair])
        src_c = gt_roots[0] if len(gt_roots) == 1 else c1
        tgt_c = c2 if src_c == c1 else c1
        gt_shift_concepts.add(src_c)
        gt_shift_concepts.add(tgt_c)
        mid = model_shift_by_pair.get(pair)
        gt_shifts_out.append(
            {
                "source_concept_id": src_c,
                "target_concept_id": tgt_c,
                "branch_id": None,
                "mechanism": "shared_etymon",
                "gt_root_concepts": gt_roots,
                "found_by_model": mid is not None,
                "matched_model_id": mid,
            }
        )

    # 8. Internal node ordering for Concept-by-Concept Comparison
    # Order: matched pairs (root first, then true tree depth/id), then unmatched model internals, then unmatched GT internals
    internal_nodes_order: list[dict[str, Any]] = []
    seen_model_internals: set[str] = set()
    seen_true_internals: set[str] = set()

    for tnid in true_internals:
        if tnid in true_to_model_node_map:
            mnid = true_to_model_node_map[tnid]
            seen_model_internals.add(mnid)
            seen_true_internals.add(tnid)
            internal_nodes_order.append(
                {
                    "key": tnid,
                    "kind": "matched",
                    "model_node_id": mnid,
                    "true_node_id": tnid,
                    "label": f"{mnid} ↔ {tnid}",
                    "is_root": tnid == true_root_id,
                }
            )

    for mnid in model_internals:
        if mnid in seen_model_internals:
            continue
        seen_model_internals.add(mnid)
        internal_nodes_order.append(
            {
                "key": f"model:{mnid}",
                "kind": "model_only",
                "model_node_id": mnid,
                "true_node_id": None,
                "label": f"{mnid} (Model only)",
                "is_root": mnid == model_root_id,
            }
        )

    for tnid in true_internals:
        if tnid in seen_true_internals:
            continue
        seen_true_internals.add(tnid)
        internal_nodes_order.append(
            {
                "key": f"gt:{tnid}",
                "kind": "gt_only",
                "model_node_id": None,
                "true_node_id": tnid,
                "label": f"{tnid} (GT only)",
                "is_root": tnid == true_root_id,
            }
        )

    # 9. Concept-by-concept proto comparison + leaf annotations
    eval_proto = (eval_report or {}).get("proto_reconstruction") or {}
    eval_item_scores = eval_proto.get("item_scores") or {}
    eval_regime = str((eval_report or {}).get("regime") or "blind_observed__subtree_only")
    eval_view = str((eval_report or {}).get("view") or "raw_tokens")
    primary_rv_keys = (
        f"{eval_regime}|{eval_view}",
        "blind_observed__subtree_only|raw_tokens",
        "blind_observed__with_outgroups|raw_tokens",
    )

    fallback_matched_total = 0
    fallback_matched_eval = 0
    fallback_matched_exact = 0
    fallback_feat_neds: list[float] = []
    fallback_tok_neds: list[float] = []
    fallback_val_total = 0
    fallback_val_exact = 0
    fallback_val_feat_neds: list[float] = []

    concepts_comparison: dict[str, dict[str, Any]] = {}
    for cid in concept_order:
        by_node = forms_by_concept.get(cid) or {}
        node_comps: dict[str, dict[str, Any]] = {}

        has_exact = False
        has_near = False
        has_mismatch = False
        has_unreconstructed = False
        has_validated_target = False

        for ncol in internal_nodes_order:
            nkey = ncol["key"]
            kind = ncol["kind"]
            mnid = ncol["model_node_id"]
            tnid = ncol["true_node_id"]

            gt_flist = (by_node.get(tnid) or []) if tnid else []
            gt_tokens = [str(t) for t in (gt_flist[0].get("tokens") or ())] if gt_flist else []
            gt_form = str(gt_flist[0].get("form") or _tokens_to_surface(gt_tokens)) if gt_flist else None

            model_tokens = (node_proto_forms.get(mnid) or {}).get(cid) if mnid else None
            model_form = _tokens_to_surface(model_tokens) if model_tokens else None
            cands = (node_proto_candidates.get(mnid) or {}).get(cid) if mnid else None
            cand_count = len(cands) if cands else (1 if model_tokens else 0)

            # Resolve oracle validity for (tnid, cid)
            ora_val: str | None = None
            ora_tie_alts: list[list[str]] = []
            if tnid:
                ora_rec = oracle_records.get(f"{tnid}|{cid}") or {}
                ora_rv = ora_rec.get("rv") or {}
                for rv_k in primary_rv_keys:
                    cell = ora_rv.get(rv_k)
                    if cell:
                        if cell.get("v"):
                            ora_val = str(cell["v"])
                        for alt_str in cell.get("ta") or ():
                            alt_toks = [t for t in str(alt_str).split() if t]
                            if alt_toks:
                                ora_tie_alts.append(alt_toks)
                        break

            exact_flag: bool | None = None
            feat_ned: float | None = None
            tok_ned: float | None = None
            status: str

            if kind == "matched" and tnid:
                item_sc = eval_item_scores.get(f"{tnid}:{cid}")
                if item_sc and item_sc.get("target_validity"):
                    ora_val = str(item_sc["target_validity"])
                if ora_val == "validated_target":
                    has_validated_target = True

                fallback_matched_total += 1
                if ora_val == "validated_target":
                    fallback_val_total += 1

                if not model_tokens:
                    status = "unreconstructed"
                    has_unreconstructed = True
                elif not gt_tokens:
                    status = "model_only"
                else:
                    fallback_matched_eval += 1
                    if item_sc is not None:
                        exact_flag = bool(item_sc.get("exact", False))
                        feat_ned = _round_opt(item_sc.get("feature_ned"), 4)
                        tok_ned = _round_opt(item_sc.get("token_ned"), 4)
                    else:
                        gold_targets = [gt_tokens]
                        for alt in ora_tie_alts:
                            if alt not in gold_targets:
                                gold_targets.append(alt)
                        best_tok = min(
                            (
                                (_levenshtein_ned(model_tokens, g, weighted=False), g)
                                for g in gold_targets
                            ),
                            key=lambda x: x[0],
                        )
                        tok_ned = _round_opt(best_tok[0], 4)
                        exact_flag = model_tokens == best_tok[1] or _strip_boundaries(model_tokens) == _strip_boundaries(best_tok[1])
                        feat_ned = _round_opt(
                            0.0 if exact_flag else _levenshtein_ned(model_tokens, best_tok[1], weighted=True),
                            4,
                        )
                    if exact_flag:
                        status = "exact"
                        has_exact = True
                        fallback_matched_exact += 1
                        if ora_val == "validated_target":
                            fallback_val_exact += 1
                    elif (feat_ned is not None and feat_ned <= _NEAR_MATCH_NED_THRESHOLD) or (
                        feat_ned is None and tok_ned is not None and tok_ned <= _NEAR_MATCH_NED_THRESHOLD
                    ):
                        status = "near"
                        has_near = True
                    else:
                        status = "mismatch"
                        has_mismatch = True

                    if feat_ned is not None:
                        fallback_feat_neds.append(feat_ned)
                        if ora_val == "validated_target":
                            fallback_val_feat_neds.append(feat_ned)
                    if tok_ned is not None:
                        fallback_tok_neds.append(tok_ned)

            elif kind == "model_only":
                status = "model_only" if model_tokens else "unreconstructed"
            else:
                status = "gt_only"
                if ora_val == "validated_target":
                    has_validated_target = True

            node_comps[nkey] = {
                "gt_form": gt_form,
                "gt_tokens": gt_tokens,
                "model_form": model_form,
                "model_tokens": model_tokens or [],
                "candidates_count": cand_count,
                "status": status,
                "exact": exact_flag,
                "feature_ned": feat_ned,
                "token_ned": tok_ned,
                "oracle_validity": ora_val,
            }

        # Leaf annotations keyed by true_leaf_id
        leaf_annotations: dict[str, dict[str, Any]] = {}
        has_gt_loan = False
        has_model_borrowing = cid in model_borrowing_concepts
        for true_lid in true_leaves:
            blind_lid = true_to_blind_leaf.get(true_lid, true_lid)
            flist = by_node.get(true_lid) or []
            bfid = str(flist[0].get("form_id") or "") if flist else ""
            attested_toks = flist[0].get("tokens") or [] if flist else []
            gt_loan = gt_loans_by_key.get((cid, true_lid))
            if gt_loan:
                has_gt_loan = True
            mod_b = borrowings_by_blind_fid.get(bfid)
            if mod_b:
                has_model_borrowing = True
            fwd_toks = (forward_leaf_preds.get(blind_lid) or {}).get(cid)
            fwd_exact: bool | None = None
            if fwd_toks and attested_toks:
                fwd_exact = _strip_boundaries(fwd_toks) == _strip_boundaries(attested_toks)
            leaf_annotations[true_lid] = {
                "blind_leaf_id": blind_lid,
                "blind_form_id": bfid,
                "model_cluster_id": form_to_model_cluster.get(bfid),
                "model_borrowing": (
                    {
                        "id": mod_b["id"],
                        "status": mod_b["status"],
                        "donor": mod_b["donor"],
                        "donor_true_id": mod_b["donor_true_id"],
                        "after_rule": mod_b["after_rule"],
                        "before_rule": mod_b["before_rule"],
                        "verdict": mod_b["verdict"],
                    }
                    if mod_b
                    else None
                ),
                "gt_loan": gt_loan,
                "forward_pred_form": _tokens_to_surface(fwd_toks) if fwd_toks else None,
                "forward_pred_tokens": fwd_toks or [],
                "forward_exact": fwd_exact,
                "morpheme_boundaries": model_morpheme_bounds.get(bfid) or [],
            }

        # Concept-level summary status (prioritize Root if present, else best matched status)
        root_comp = node_comps.get(true_root_id)
        if root_comp and root_comp["status"] in ("exact", "near", "mismatch", "unreconstructed"):
            summary_status = root_comp["status"]
        elif has_exact:
            summary_status = "exact"
        elif has_near:
            summary_status = "near"
        elif has_mismatch:
            summary_status = "mismatch"
        else:
            summary_status = "unreconstructed"

        concepts_comparison[cid] = {
            "node_comparisons": node_comps,
            "leaf_annotations": leaf_annotations,
            "summary_status": summary_status,
            "has_exact": has_exact,
            "has_near": has_near,
            "has_mismatch": has_mismatch,
            "has_unreconstructed": has_unreconstructed,
            "has_validated_target": has_validated_target,
            "has_gt_loan": has_gt_loan,
            "has_model_borrowing": has_model_borrowing,
            "has_gt_sem_shift": cid in gt_shift_concepts,
            "has_model_sem_shift": cid in model_shift_concepts,
        }

    # 10. Build Run Telemetry & 6-Axis Scorecard
    telemetry: dict[str, Any] = {}
    if isinstance(run_summary, Mapping):
        comp = run_summary.get("compaction") or {}
        comp_total = sum(
            int(comp.get(k) or 0)
            for k in (
                "soft_compaction_count",
                "prespill_compaction_count",
                "emergency_compaction_count",
                "voluntary_compaction_count",
                "deterministic_emergency_trim_count",
            )
        )
        telemetry = {
            "run_id": run_summary.get("run_id"),
            "mode": run_summary.get("mode"),
            "turn_count": run_summary.get("turn_count"),
            "tool_call_count": run_summary.get("tool_call_count"),
            "final_rev": run_summary.get("final_rev"),
            "finalized": run_summary.get("finalized"),
            "compactions_total": comp_total,
            "compaction": dict(comp) if isinstance(comp, Mapping) else {},
            "tokens_reclaimed_total": comp.get("tokens_reclaimed_total") if isinstance(comp, Mapping) else None,
        }

    def _compact_proto_slice(sl: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(sl, Mapping):
            return None
        return {
            "count": sl.get("count"),
            "evaluated_count": sl.get("evaluated_count"),
            "raw_exact_rate": _round_opt(sl.get("raw_exact_rate"), 4),
            "feature_ned": _round_opt(sl.get("raw_mean_feature_ned"), 4),
            "token_ned": _round_opt(sl.get("raw_mean_token_ned"), 4),
            "bcubed_f1": _round_opt(sl.get("raw_relabel_invariant_corpus_bcubed_f1"), 4),
        }

    matched_internal_count = sum(1 for tnid in true_internals if tnid in true_to_model_node_map)
    total_true_internal_count = len(true_internals)

    if eval_report:
        phy_sc = {
            "unrooted_f1": _round_opt((eval_phy.get("unrooted_splits") or {}).get("f1"), 4),
            "rooted_f1": _round_opt((eval_phy.get("rooted_splits") or {}).get("f1"), 4),
            "quartets_f1": _round_opt((eval_phy.get("quartets") or {}).get("f1"), 4),
            "cid": _round_opt(eval_phy.get("generalized_rf_cid"), 4),
            "cid_similarity": _round_opt(eval_phy.get("generalized_rf_similarity"), 4),
            "classic_rf": _round_opt(eval_phy.get("classic_normalized_rf"), 4),
            "root_exact": eval_phy.get("root_exact"),
            "root_distance_edges": eval_phy.get("root_distance_edges"),
            "matched_internal_count": eval_phy.get("matched_internal_node_count", matched_internal_count),
            "total_true_internal_count": eval_phy.get("total_true_internal_node_count", total_true_internal_count),
            "clade_coverage": _round_opt(eval_phy.get("clade_matched_node_coverage"), 4),
        }
        btv = eval_proto.get("by_target_validity") or {}
        proto_sc = {
            "overall": _compact_proto_slice(eval_proto.get("overall")),
            "root_only": _compact_proto_slice(eval_proto.get("root_only")),
            "validated_target": _compact_proto_slice(btv.get("validated_target")),
            "underdetermined": _compact_proto_slice(btv.get("underdetermined")),
            "by_node": {
                str(nid): _compact_proto_slice(sl)
                for nid, sl in (eval_proto.get("by_node") or {}).items()
            },
            "delta_exact_vs_loo_ctmc": _round_opt(eval_proto.get("delta_exact_vs_loo_ctmc"), 4),
            "delta_exact_vs_sankoff": _round_opt(eval_proto.get("delta_exact_vs_sankoff"), 4),
            "level_i_efficiency_ratio": _round_opt(eval_proto.get("level_i_efficiency_ratio"), 4),
        }
        rext = eval_rc.get("rule_extension_overall") or {}
        rules_sc = {
            "rule_extension_f1": _round_opt(rext.get("f1"), 4),
            "rule_extension_tp": rext.get("true_positives"),
            "rule_extension_fp": rext.get("false_positives"),
            "rule_extension_fn": rext.get("false_negatives"),
            "forward_leaf_exact_rate": _round_opt(eval_rc.get("forward_leaf_exact_rate"), 4),
            "forward_leaf_feature_ned": _round_opt(eval_rc.get("forward_leaf_feature_ned"), 4),
            "forward_leaf_token_ned": _round_opt(eval_rc.get("forward_leaf_token_ned"), 4),
            "kendall_tau_b": _round_opt(eval_rc.get("relative_order_kendall_tau_b"), 4),
            "precedence_accuracy": _round_opt(eval_rc.get("relative_order_precedence_accuracy"), 4),
            "natural_class_f1": _round_opt(eval_rc.get("natural_class_generalization_f1"), 4),
            "matched_rule_count": len(eval_rc.get("matched_rules") or ()),
            "total_model_rules": total_model_rules,
        }
        eval_cm = eval_report.get("cognacy_morphology_orthography") or {}
        form_bc = eval_cm.get("form_cognacy_bcubed") or {}
        span_bc = eval_cm.get("span_cognacy_bcubed") or {}
        mb_all = eval_cm.get("morpheme_boundary_overall") or {}
        mb_exp = eval_cm.get("morpheme_boundary_explicit") or {}
        mb_fus = eval_cm.get("morpheme_boundary_fused") or {}
        ccs = eval_cm.get("cross_concept_shift") or {}
        typo = eval_cm.get("typo_recovery") or {}
        cm_sc = {
            "form_bcubed_f1": _round_opt(form_bc.get("f1"), 4),
            "form_bcubed_p": _round_opt(form_bc.get("precision"), 4),
            "form_bcubed_r": _round_opt(form_bc.get("recall"), 4),
            "span_bcubed_f1": _round_opt(span_bc.get("f1"), 4),
            "morpheme_boundary_f1": _round_opt(mb_all.get("f1"), 4),
            "morpheme_boundary_explicit_f1": _round_opt(mb_exp.get("f1"), 4),
            "morpheme_boundary_fused_f1": _round_opt(mb_fus.get("f1"), 4),
            "cross_concept_shift_f1": _round_opt(ccs.get("f1"), 4),
            "cross_concept_shift_tp": ccs.get("true_positives"),
            "cross_concept_shift_fp": ccs.get("false_positives"),
            "cross_concept_shift_fn": ccs.get("false_negatives"),
            "root_concept_candidate_recall": _round_opt(eval_cm.get("root_concept_candidate_recall"), 4),
            "typo_recovery_f1": _round_opt(typo.get("f1"), 4) if typo else None,
            "orthography_false_emendation_rate": _round_opt(eval_cm.get("orthography_false_emendation_rate"), 4),
        }
        eval_bor = eval_report.get("borrowing") or {}
        ld = eval_bor.get("loan_detection") or {}
        bor_sc = {
            "f1": _round_opt(ld.get("f1"), 4),
            "precision": _round_opt(ld.get("precision"), 4),
            "recall": _round_opt(ld.get("recall"), 4),
            "tp": ld.get("true_positives"),
            "fp": ld.get("false_positives"),
            "fn": ld.get("false_negatives"),
            "model_borrowed_count": model_borrowed_count,
            "model_suspect_count": model_suspect_count,
            "stratum_recall": {
                str(k): _round_opt(v, 4) for k, v in (eval_bor.get("stratum_recall") or {}).items()
            },
        }
    else:
        # Lightweight pure-Python fallback summary when eval_report.json is absent
        all_true_lset = true_clade_leaves.get(true_root_id, frozenset())
        true_rooted_splits = {
            ls for nid, ls in true_clade_leaves.items() if 1 < len(ls) < len(all_true_lset)
        }
        mod_rooted_splits = {
            ls for nid, ls in model_clade_leaves.items() if 1 < len(ls) < len(all_true_lset)
        }
        r_tp = len(true_rooted_splits & mod_rooted_splits)
        r_fp = len(mod_rooted_splits - true_rooted_splits)
        r_fn = len(true_rooted_splits - mod_rooted_splits)
        r_f1 = (2.0 * r_tp / (2.0 * r_tp + r_fp + r_fn)) if (2 * r_tp + r_fp + r_fn) > 0 else 1.0
        phy_sc = {
            "unrooted_f1": None,
            "rooted_f1": round(r_f1, 4),
            "quartets_f1": None,
            "cid": None,
            "cid_similarity": None,
            "classic_rf": None,
            "root_exact": (
                matched_node_map.get(model_root_id) == true_root_id
                and len(true_by_id.get(true_root_id, {}).get("children") or ())
                == len(model_by_id.get(model_root_id, {}).get("children") or ())
                and r_fp == 0
                and r_fn == 0
            ),
            "root_distance_edges": None,
            "matched_internal_count": matched_internal_count,
            "total_true_internal_count": total_true_internal_count,
            "clade_coverage": round(matched_internal_count / float(max(1, total_true_internal_count)), 4),
        }
        proto_sc = {
            "overall": {
                "count": fallback_matched_total,
                "evaluated_count": fallback_matched_eval,
                "raw_exact_rate": round(fallback_matched_exact / float(fallback_matched_eval), 4)
                if fallback_matched_eval > 0
                else None,
                "feature_ned": round(sum(fallback_feat_neds) / float(len(fallback_feat_neds)), 4)
                if fallback_feat_neds
                else None,
                "token_ned": round(sum(fallback_tok_neds) / float(len(fallback_tok_neds)), 4)
                if fallback_tok_neds
                else None,
                "bcubed_f1": None,
            },
            "root_only": None,
            "validated_target": (
                {
                    "count": fallback_val_total,
                    "evaluated_count": len(fallback_val_feat_neds),
                    "raw_exact_rate": round(fallback_val_exact / float(len(fallback_val_feat_neds)), 4)
                    if fallback_val_feat_neds
                    else None,
                    "feature_ned": round(sum(fallback_val_feat_neds) / float(len(fallback_val_feat_neds)), 4)
                    if fallback_val_feat_neds
                    else None,
                    "token_ned": None,
                    "bcubed_f1": None,
                }
                if fallback_val_total > 0
                else None
            ),
            "underdetermined": None,
            "by_node": {},
            "delta_exact_vs_loo_ctmc": None,
            "delta_exact_vs_sankoff": None,
            "level_i_efficiency_ratio": None,
        }
        tot_fwd_eval = sum(s["evaluated"] for s in leaf_forward_stats.values())
        tot_fwd_exact = sum(s["exact"] for s in leaf_forward_stats.values())
        rules_sc = {
            "rule_extension_f1": None,
            "rule_extension_tp": None,
            "rule_extension_fp": None,
            "rule_extension_fn": None,
            "forward_leaf_exact_rate": round(tot_fwd_exact / float(tot_fwd_eval), 4) if tot_fwd_eval > 0 else None,
            "forward_leaf_feature_ned": None,
            "forward_leaf_token_ned": None,
            "kendall_tau_b": None,
            "precedence_accuracy": None,
            "natural_class_f1": None,
            "matched_rule_count": 0,
            "total_model_rules": total_model_rules,
        }
        sh_tp = sum(1 for s in model_shifts_out if s["verdict"] == "tp")
        sh_fp = sum(1 for s in model_shifts_out if s["verdict"] == "fp")
        sh_fn = max(0, len(true_shift_pairs) - sh_tp)
        sh_f1 = (2.0 * sh_tp / (2.0 * sh_tp + sh_fp + sh_fn)) if (2 * sh_tp + sh_fp + sh_fn) > 0 else None
        cm_sc = {
            "form_bcubed_f1": None,
            "form_bcubed_p": None,
            "form_bcubed_r": None,
            "span_bcubed_f1": None,
            "morpheme_boundary_f1": None,
            "morpheme_boundary_explicit_f1": None,
            "morpheme_boundary_fused_f1": None,
            "cross_concept_shift_f1": _round_opt(sh_f1, 4),
            "cross_concept_shift_tp": sh_tp,
            "cross_concept_shift_fp": sh_fp,
            "cross_concept_shift_fn": sh_fn,
            "root_concept_candidate_recall": None,
            "typo_recovery_f1": None,
            "orthography_false_emendation_rate": None,
        }
        b_tp = sum(1 for b in borrowings_comparison if b["verdict"] == "tp")
        b_fp = sum(1 for b in borrowings_comparison if b["verdict"] == "fp")
        b_fn = max(0, len(gt_loans_flat) - b_tp)
        b_f1 = (2.0 * b_tp / (2.0 * b_tp + b_fp + b_fn)) if (2 * b_tp + b_fp + b_fn) > 0 else None
        bor_sc = {
            "f1": _round_opt(b_f1, 4),
            "precision": round(b_tp / float(b_tp + b_fp), 4) if (b_tp + b_fp) > 0 else None,
            "recall": round(b_tp / float(b_tp + b_fn), 4) if (b_tp + b_fn) > 0 else None,
            "tp": b_tp,
            "fp": b_fp,
            "fn": b_fn,
            "model_borrowed_count": model_borrowed_count,
            "model_suspect_count": model_suspect_count,
            "stratum_recall": {},
        }

    substance_sc: dict[str, Any] | None = None
    if isinstance(substance_audit, Mapping):
        substance_sc = {
            "evaluator_version": substance_audit.get("evaluator_version"),
            "rev": substance_audit.get("rev"),
            "passed": bool(substance_audit.get("passed", False)),
            "blocking_count": int(substance_audit.get("blocking_count", 0)),
            "advisory_count": int(substance_audit.get("advisory_count", 0)),
            "checks_executed": [str(c) for c in (substance_audit.get("checks_executed") or ())],
            "counts_by_check": {
                str(k): int(v) for k, v in (substance_audit.get("counts_by_check") or {}).items()
            },
            "findings": [
                {
                    "check_kind": str(f.get("check_kind") or ""),
                    "severity": str(f.get("severity") or "advisory"),
                    "edge_key": str(f.get("edge_key") or f.get("subject_id") or ""),
                    "summary": str(f.get("summary") or ""),
                    "remediation": str(f.get("remediation") or ""),
                    "evidence": dict(f.get("evidence") or {}),
                }
                for f in (substance_audit.get("findings") or ())
            ],
        }

    leaf_mapping_list = [
        {"blind_id": bl, "true_id": tl}
        for bl, tl in sorted(effective_blind_leaf_map.items())
    ]

    return {
        "submission_id": submission_id,
        "label": str(artifacts["label"]),
        "dataset_id": str(artifacts.get("dataset_id") or family_id),
        "schema_version": str(sub.get("schema_version") or "synthphylo-submission-v1"),
        "has_eval_report": eval_report is not None,
        "has_run_summary": run_summary is not None,
        "has_substance_audit": substance_audit is not None,
        "eval_regime": eval_regime if eval_report else None,
        "eval_view": eval_view if eval_report else None,
        "telemetry": telemetry,
        "leaf_mapping": leaf_mapping_list,
        "matched_node_map": matched_node_map,
        "true_to_model_node_map": true_to_model_node_map,
        "compressed_branch_paths": compressed_branch_paths,
        "model_tree": model_tree,
        "branch_rules": dict(model_rules_by_branch),
        "scorecard": {
            "phylogeny": phy_sc,
            "proto": proto_sc,
            "rules": rules_sc,
            "cognacy_morphology": cm_sc,
            "borrowing": bor_sc,
            "substance_audit": substance_sc,
        },
        "internal_nodes_order": internal_nodes_order,
        "concepts": concepts_comparison,
        "borrowings_comparison": borrowings_comparison,
        "gt_loans": gt_loans_flat,
        "semantic_shifts_comparison": {
            "model_shifts": model_shifts_out,
            "gt_shifts": gt_shifts_out,
        },
    }


__all__ = [
    "extract_reconstruction_payload",
    "load_submission_artifacts",
    "parse_submission_spec",
]
