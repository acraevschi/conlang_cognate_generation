"""Conditioned birth-death phylogeny generator with polytomies, outgroups, and Newick export.

Generates time-calibrated rooted ultrametric phylogenies deterministically from
``TreeConfig`` and ``SeedHierarchy.generator("tree")`` using the exact
reconstructed birth-death speciation-time distribution conditioned on extant
leaf count ``num_leaves`` and crown depth ``root_depth_ky`` (Stadler 2011;
Yang & Rannala 1997).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from pydantic import Field, field_validator, model_validator

from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    PosFloat,
    SynthPhyloModel,
    validate_safe_identifier,
)
from conlang_cognate_generation.schemas.config import TreeConfig

_TIME_EPS: float = 1e-12
_OUTGROUP_STEM_FRACTION: float = 0.25
_MAX_NON_SINGLETON_BASAL_FRACTION: float = 0.55
_BALANCED_BASAL_MIN_LEAVES: int = 5
_BALANCED_BASAL_MAX_ATTEMPTS: int = 50


class PhyloNode(SynthPhyloModel):
    """Immutable node in a time-calibrated phylogenetic tree."""

    node_id: NonEmptyStr
    parent_id: NonEmptyStr | None = None
    children_ids: tuple[NonEmptyStr, ...] = ()
    time_from_root_ky: NonNegFloat
    is_leaf: bool
    is_root: bool
    is_outgroup: bool = False
    depth: NonNegInt = 0

    @field_validator("node_id", mode="after")
    @classmethod
    def _validate_node_id(cls, value: str) -> str:
        return validate_safe_identifier(value, field_name="node_id")

    @field_validator("parent_id", mode="after")
    @classmethod
    def _validate_parent_id(cls, value: str | None) -> str | None:
        if value is not None:
            return validate_safe_identifier(value, field_name="parent_id")
        return value

    @model_validator(mode="after")
    def _validate_structure(self) -> PhyloNode:
        if self.is_root and self.parent_id is not None:
            raise ValueError(f"Root node {self.node_id!r} cannot have parent_id={self.parent_id!r}")
        if not self.is_root and self.parent_id is None:
            raise ValueError(f"Non-root node {self.node_id!r} must have a parent_id")
        if self.is_leaf and self.children_ids:
            raise ValueError(f"Leaf node {self.node_id!r} cannot have children")
        if not self.is_leaf and len(self.children_ids) < 2:
            raise ValueError(
                f"Internal node {self.node_id!r} must have at least 2 children, "
                f"got {len(self.children_ids)}"
            )
        return self


class PhyloEdge(SynthPhyloModel):
    """Immutable directed branch ``parent_id -> child_id`` with exact calendar bounds."""

    branch_id: NonEmptyStr
    parent_id: NonEmptyStr
    child_id: NonEmptyStr
    t_start_ky: NonNegFloat
    t_end_ky: PosFloat
    duration_ky: PosFloat
    is_terminal: bool
    is_outgroup: bool = False

    @model_validator(mode="after")
    def _validate_times(self) -> PhyloEdge:
        expected_duration = self.t_end_ky - self.t_start_ky
        if expected_duration <= 0.0:
            raise ValueError(
                f"Edge {self.branch_id!r} has non-positive duration: "
                f"t_start_ky={self.t_start_ky}, t_end_ky={self.t_end_ky}"
            )
        if abs(expected_duration - self.duration_ky) > 1e-9:
            raise ValueError(
                f"Edge {self.branch_id!r} duration_ky ({self.duration_ky}) != "
                f"t_end_ky - t_start_ky ({expected_duration})"
            )
        return self


class SimulatedPhylogeny(SynthPhyloModel):
    """Immutable time-calibrated phylogeny with contemporaneous queries and Newick export."""

    root_id: NonEmptyStr
    ingroup_root_id: NonEmptyStr = "N00"
    root_depth_ky: PosFloat
    total_depth_ky: PosFloat
    include_outgroup: bool = False
    nodes: tuple[PhyloNode, ...] = Field(min_length=3)
    edges: tuple[PhyloEdge, ...] = Field(min_length=2)
    ingroup_leaf_ids: tuple[NonEmptyStr, ...] = Field(min_length=3)
    outgroup_leaf_ids: tuple[NonEmptyStr, ...] = ()
    leaf_ids: tuple[NonEmptyStr, ...] = Field(min_length=3)
    internal_node_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_consistency(self) -> SimulatedPhylogeny:
        node_map = {n.node_id: n for n in self.nodes}
        if len(node_map) != len(self.nodes):
            raise ValueError("Duplicate node_id entries in SimulatedPhylogeny.nodes")
        if self.root_id not in node_map or not node_map[self.root_id].is_root:
            raise ValueError(f"root_id {self.root_id!r} is missing or not marked is_root=True")
        if self.ingroup_root_id not in node_map:
            raise ValueError(f"ingroup_root_id {self.ingroup_root_id!r} is missing from nodes")
        if len(self.edges) != len(self.nodes) - 1:
            raise ValueError(
                f"Tree invariant violated: expected {len(self.nodes) - 1} edges, got {len(self.edges)}"
            )
        edge_ids = {e.branch_id for e in self.edges}
        if len(edge_ids) != len(self.edges):
            raise ValueError("Duplicate branch_id entries in SimulatedPhylogeny.edges")
        return self

    def _node_index(self) -> dict[str, PhyloNode]:
        return {node.node_id: node for node in self.nodes}

    def _edge_index(self) -> dict[str, PhyloEdge]:
        return {edge.branch_id: edge for edge in self.edges}

    def _incoming_index(self) -> dict[str, PhyloEdge]:
        return {edge.child_id: edge for edge in self.edges}

    def node(self, node_id: str) -> PhyloNode:
        """Return the ``PhyloNode`` with ID ``node_id``."""
        try:
            return self._node_index()[node_id]
        except KeyError as exc:
            raise KeyError(f"Unknown node_id: {node_id!r}") from exc

    def edge(self, branch_id: str) -> PhyloEdge:
        """Return the ``PhyloEdge`` with ID ``branch_id`` (or matching child ``node_id``)."""
        by_branch = self._edge_index()
        if branch_id in by_branch:
            return by_branch[branch_id]
        by_child = self._incoming_index()
        if branch_id in by_child:
            return by_child[branch_id]
        raise KeyError(f"Unknown branch_id or child node_id: {branch_id!r}")

    def incoming_edge(self, node_id: str) -> PhyloEdge | None:
        """Return the edge entering ``node_id``, or ``None`` for the root."""
        if node_id not in self._node_index():
            raise KeyError(f"Unknown node_id: {node_id!r}")
        return self._incoming_index().get(node_id)

    def outgoing_edges(self, node_id: str) -> tuple[PhyloEdge, ...]:
        """Return all child edges leaving ``node_id`` in child order."""
        node = self.node(node_id)
        incoming = self._incoming_index()
        return tuple(incoming[child_id] for child_id in node.children_ids)

    def preorder_nodes(self) -> tuple[PhyloNode, ...]:
        """Return nodes in deterministic root-to-tip pre-order."""
        return self.nodes

    def postorder_nodes(self) -> tuple[PhyloNode, ...]:
        """Return nodes in deterministic tip-to-root post-order."""
        node_map = self._node_index()
        ordered: list[PhyloNode] = []

        def _visit(nid: str) -> None:
            current = node_map[nid]
            for child_id in current.children_ids:
                _visit(child_id)
            ordered.append(current)

        _visit(self.root_id)
        return tuple(ordered)

    def preorder_edges(self) -> tuple[PhyloEdge, ...]:
        """Return edges in deterministic root-to-tip pre-order."""
        return self.edges

    def active_branches_at(self, t_ky: float) -> tuple[PhyloEdge, ...]:
        """Return all contemporaneous lineages alive at calendar time ``t_ky``.

        Uses half-open intervals ``[t_start_ky, t_end_ky)`` for interior times
        so lineages are never double-counted at speciation events, and returns
        all terminal leaf branches at the present ``t_ky == total_depth_ky``.
        """
        if t_ky < -_TIME_EPS or t_ky > self.total_depth_ky + _TIME_EPS:
            return ()
        t_clamped = min(max(float(t_ky), 0.0), self.total_depth_ky)
        if abs(t_clamped - self.total_depth_ky) <= _TIME_EPS:
            return tuple(edge for edge in self.edges if edge.is_terminal)
        return tuple(
            edge
            for edge in self.edges
            if (edge.t_start_ky - _TIME_EPS) <= t_clamped < (edge.t_end_ky - _TIME_EPS)
        )

    def descendant_leaves(self, node_id: str) -> tuple[str, ...]:
        """Return all descendant leaf IDs beneath ``node_id`` in pre-order."""
        node_map = self._node_index()
        if node_id not in node_map:
            raise KeyError(f"Unknown node_id: {node_id!r}")
        leaves: list[str] = []

        def _collect(nid: str) -> None:
            current = node_map[nid]
            if current.is_leaf:
                leaves.append(current.node_id)
                return
            for child_id in current.children_ids:
                _collect(child_id)

        _collect(node_id)
        return tuple(leaves)

    def ancestors(self, node_id: str) -> tuple[str, ...]:
        """Return ancestor node IDs from ``node_id``'s parent up to ``root_id``."""
        node_map = self._node_index()
        if node_id not in node_map:
            raise KeyError(f"Unknown node_id: {node_id!r}")
        chain: list[str] = []
        parent = node_map[node_id].parent_id
        while parent is not None:
            chain.append(parent)
            parent = node_map[parent].parent_id
        return tuple(chain)

    def polytomy_nodes(self) -> tuple[PhyloNode, ...]:
        """Return all internal nodes with out-degree strictly greater than 2."""
        return tuple(node for node in self.nodes if not node.is_leaf and len(node.children_ids) > 2)

    def max_out_degree(self) -> int:
        """Return the maximum number of children of any internal node."""
        return max(len(node.children_ids) for node in self.nodes if not node.is_leaf)

    def to_newick(
        self,
        dataset_prefix: str | None = None,
        *,
        branch_lengths: Mapping[str, float] | None = None,
        precision: int = 6,
        include_root_length: bool = False,
    ) -> str:
        """Export a valid rooted Newick string with explicit internal node labels.

        Parameters
        ----------
        dataset_prefix:
            When supplied, emits single-quoted labels ``'<prefix>:<node_id>'``
            compatible with downstream ``cldf.py`` dataset-scoped IDs and
            ``newick.loads``.
        branch_lengths:
            Optional mapping from ``branch_id`` (or child ``node_id``) to
            custom evolutionary branch lengths (e.g., clock-scaled lengths).
            Defaults to exact calendar ``duration_ky``.
        precision:
            Decimal digits for formatted branch lengths.
        include_root_length:
            Whether to append ``:0.000000`` on the root label.
        """
        if dataset_prefix is not None:
            validate_safe_identifier(dataset_prefix, field_name="dataset_prefix")
        if precision < 1:
            raise ValueError(f"precision must be >= 1, got {precision}")

        node_map = self._node_index()
        incoming = self._incoming_index()

        def _fmt_label(nid: str) -> str:
            if dataset_prefix is None:
                return nid
            return f"'{dataset_prefix}:{nid}'"

        def _edge_length(nid: str) -> float:
            edge = incoming[nid]
            if branch_lengths is None:
                return edge.duration_ky
            if edge.branch_id in branch_lengths:
                length = float(branch_lengths[edge.branch_id])
            elif edge.child_id in branch_lengths:
                length = float(branch_lengths[edge.child_id])
            else:
                raise KeyError(
                    f"branch_lengths missing entry for {edge.branch_id!r} (child {edge.child_id!r})"
                )
            if length < 0.0 or not math.isfinite(length):
                raise ValueError(f"Invalid branch length {length!r} for edge {edge.branch_id!r}")
            return length

        def _serialize(nid: str, is_root: bool) -> str:
            current = node_map[nid]
            label = _fmt_label(nid)
            if current.is_leaf:
                body = label
            else:
                children_str = ",".join(_serialize(cid, False) for cid in current.children_ids)
                body = f"({children_str}){label}"
            if is_root:
                if include_root_length:
                    return f"{body}:{0.0:.{precision}f}"
                return body
            return f"{body}:{_edge_length(nid):.{precision}f}"

        return _serialize(self.root_id, True) + ";"


# ---------------------------------------------------------------------------
# Internal mutable tree representation for construction & polytomy collapse
# ---------------------------------------------------------------------------


@dataclass
class _DraftNode:
    uid: int
    time_from_root_ky: float
    parent: _DraftNode | None = None
    children: list[_DraftNode] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


def _birth_death_cdf(s: float, crown_age: float, lam: float, mu: float) -> float:
    """Exact CDF F(s | T, lam, mu) of a reconstructed speciation time backward from present."""
    if s <= 0.0:
        return 0.0
    if s >= crown_age:
        return 1.0
    r = lam - mu
    if abs(r * crown_age) < 1e-7:
        return (s * (1.0 + lam * crown_age)) / (crown_age * (1.0 + lam * s))
    ratio = mu / lam
    if r > 0.0:
        exp_rs = math.exp(-r * s)
        exp_rt = math.exp(-r * crown_age)
        num = (1.0 - exp_rs) / (1.0 - ratio * exp_rs)
        den = (1.0 - exp_rt) / (1.0 - ratio * exp_rt)
        return num / den
    # Supercritical extinction (mu > lam): use decaying exponentials e^{-q t} to avoid overflow.
    q = -r
    exp_qs = math.exp(-q * s)
    exp_qt = math.exp(-q * crown_age)
    num = (1.0 - exp_qs) / (ratio - exp_qs)
    den = (1.0 - exp_qt) / (ratio - exp_qt)
    return num / den


def _sample_stadler_speciation_times(
    num_internal_nonroot: int,
    crown_age: float,
    birth_rate: float,
    death_rate: float,
    min_terminal_age: float,
    rng: np.random.Generator,
) -> list[float]:
    """Sample ``num_internal_nonroot`` forward speciation times in ``(0, crown_age - min_terminal_age]``.

    Uses inverse-CDF sampling from Stadler (2011) / Yang & Rannala (1997)
    conditioned on crown age ``crown_age`` and exact leaf count ``n``,
    truncated away from ``[0, min_terminal_age)`` backward from the present so
    terminal branches respect ``min_branch_length_ky``.
    """
    if num_internal_nonroot <= 0:
        return []

    lower_s = min(min_terminal_age, crown_age * 0.5)
    u_min = _birth_death_cdf(lower_s, crown_age, birth_rate, death_rate)
    u_draws = rng.uniform(u_min, 1.0, size=num_internal_nonroot)

    r = birth_rate - death_rate
    ratio = death_rate / birth_rate
    forward_times: list[float] = []

    if abs(r * crown_age) < 1e-7:
        for u in u_draws:
            s = (float(u) * crown_age) / (1.0 + birth_rate * crown_age * (1.0 - float(u)))
            forward_times.append(crown_age - s)
    elif r > 0.0:
        exp_rt = math.exp(-r * crown_age)
        a_t = (1.0 - exp_rt) / (1.0 - ratio * exp_rt)
        for u in u_draws:
            v = float(u) * a_t
            arg = (1.0 - v) / (1.0 - v * ratio)
            s = -math.log(max(arg, 1e-300)) / r
            forward_times.append(crown_age - s)
    else:
        q = -r
        exp_qt = math.exp(-q * crown_age)
        a_t = (1.0 - exp_qt) / (ratio - exp_qt)
        for u in u_draws:
            v = float(u) * a_t
            arg = (1.0 - v) / (1.0 - v * ratio)
            s = math.log(max(arg, 1.0)) / q
            forward_times.append(crown_age - s)

    forward_times.sort()
    return forward_times


def _build_binary_draft_tree(
    num_leaves: int,
    crown_age: float,
    forward_times: list[float],
    rng: np.random.Generator,
) -> _DraftNode:
    """Build a binary birth-death tree from sorted forward speciation times."""
    next_uid = 0

    def _new_node(t_ky: float, parent: _DraftNode | None = None) -> _DraftNode:
        nonlocal next_uid
        node = _DraftNode(uid=next_uid, time_from_root_ky=t_ky, parent=parent)
        next_uid += 1
        return node

    root = _new_node(0.0, parent=None)
    # Active pending leaves (edges currently open from their parent to present).
    active: list[_DraftNode] = [
        _new_node(crown_age, parent=root),
        _new_node(crown_age, parent=root),
    ]
    root.children.extend(active)

    for split_t in forward_times:
        idx = int(rng.integers(0, len(active)))
        target = active.pop(idx)
        target.time_from_root_ky = split_t
        left = _new_node(crown_age, parent=target)
        right = _new_node(crown_age, parent=target)
        target.children = [left, right]
        active.append(left)
        active.append(right)

    assert len(active) == num_leaves
    return root


def _collapse_edge(parent: _DraftNode, child: _DraftNode) -> None:
    """Collapse internal edge ``parent -> child``, re-parenting ``child``'s children to ``parent``."""
    idx = parent.children.index(child)
    for grandchild in child.children:
        grandchild.parent = parent
    parent.children[idx : idx + 1] = child.children
    child.children = []
    child.parent = None


def _collect_internal_edges_preorder(root: _DraftNode) -> list[tuple[_DraftNode, _DraftNode]]:
    edges: list[tuple[_DraftNode, _DraftNode]] = []

    def _walk(node: _DraftNode) -> None:
        for child in node.children:
            if not child.is_leaf:
                edges.append((node, child))
                _walk(child)

    _walk(root)
    return edges


def _apply_polytomies(
    root: _DraftNode,
    *,
    polytomy_probability: float,
    max_polytomy_degree: int,
    min_branch_length_ky: float,
    rng: np.random.Generator,
) -> None:
    """Collapse short internal edges and sample controlled hard multifurcations."""
    if polytomy_probability <= 0.0:
        return

    # Pass 1: Collapse internal branches shorter than min_branch_length_ky (shortest first)
    # whenever the resulting parent degree stays <= max_polytomy_degree.
    while True:
        short_candidates = [
            (child.time_from_root_ky - parent.time_from_root_ky, parent, child)
            for parent, child in _collect_internal_edges_preorder(root)
            if (child.time_from_root_ky - parent.time_from_root_ky) < min_branch_length_ky - _TIME_EPS
            and (len(parent.children) + len(child.children) - 1) <= max_polytomy_degree
        ]
        if not short_candidates:
            break
        short_candidates.sort(key=lambda item: (item[0], item[1].uid, item[2].uid))
        _, parent, child = short_candidates[0]
        _collapse_edge(parent, child)

    # Pass 2: Sample controlled hard multifurcations across remaining internal edges.
    # Snapshot edges in deterministic pre-order; check current parent/child validity at each step.
    snapshot = _collect_internal_edges_preorder(root)
    for _, child in snapshot:
        parent = child.parent
        if parent is None or child.is_leaf:
            continue
        merged_degree = len(parent.children) + len(child.children) - 1
        if merged_degree > max_polytomy_degree:
            continue
        if float(rng.random()) < polytomy_probability:
            _collapse_edge(parent, child)


def _max_edges_to_leaf(node: _DraftNode) -> dict[int, int]:
    heights: dict[int, int] = {}

    def _dfs(curr: _DraftNode) -> int:
        if curr.is_leaf:
            heights[curr.uid] = 0
            return 0
        h = 1 + max(_dfs(child) for child in curr.children)
        heights[curr.uid] = h
        return h

    _dfs(node)
    return heights


def _enforce_min_branch_lengths(
    root: _DraftNode,
    crown_age: float,
    min_branch_length_ky: float,
) -> bool:
    """Adjust internal node times minimally so every branch has ``duration_ky >= min_branch_length_ky``.

    Returns ``True`` if every branch satisfies ``min_branch_length_ky`` cleanly;
    returns ``False`` only if the tree's topological height makes strict
    satisfaction mathematically impossible (in which case times are spaced
    proportionally along the overly deep path).
    """
    heights = _max_edges_to_leaf(root)
    all_satisfied = True

    def _adjust(node: _DraftNode) -> None:
        nonlocal all_satisfied
        for child in node.children:
            if child.is_leaf:
                child.time_from_root_ky = crown_age
                if (crown_age - node.time_from_root_ky) < min_branch_length_ky - 1e-9:
                    all_satisfied = False
                continue

            min_t = node.time_from_root_ky + min_branch_length_ky
            max_t = crown_age - heights[child.uid] * min_branch_length_ky
            if min_t <= max_t + 1e-12:
                if child.time_from_root_ky < min_t:
                    child.time_from_root_ky = min_t
                elif child.time_from_root_ky > max_t:
                    child.time_from_root_ky = max_t
            else:
                # Path is deeper than crown_age / min_branch_length_ky: space evenly.
                all_satisfied = False
                remaining_edges = heights[child.uid] + 1
                step = (crown_age - node.time_from_root_ky) / remaining_edges
                child.time_from_root_ky = node.time_from_root_ky + step
            _adjust(child)

    root.time_from_root_ky = 0.0
    _adjust(root)
    return all_satisfied


def _canonicalize_child_order(root: _DraftNode) -> None:
    """Deterministically sort children (larger clades first, then earlier splits)."""
    leaf_counts: dict[int, int] = {}

    def _count(node: _DraftNode) -> int:
        if node.is_leaf:
            leaf_counts[node.uid] = 1
            return 1
        total = sum(_count(child) for child in node.children)
        leaf_counts[node.uid] = total
        return total

    _count(root)

    def _sort(node: _DraftNode) -> None:
        for child in node.children:
            _sort(child)
        node.children.sort(
            key=lambda c: (-leaf_counts[c.uid], c.time_from_root_ky, c.uid)
        )

    _sort(root)


def simulate_phylogeny(
    config: TreeConfig,
    seed_hierarchy: SeedHierarchy,
) -> SimulatedPhylogeny:
    """Deterministically generate a conditioned birth-death phylogeny from ``TreeConfig``.

    Uses strictly ``seed_hierarchy.generator("tree")`` so phylogeny generation
    is 100% CRN-invariant to all other simulation subsystems.
    """
    rng = seed_hierarchy.generator("tree")
    n = config.num_leaves
    crown_age = float(config.root_depth_ky)
    delta = float(config.min_branch_length_ky)

    # For N >= 5-leaf trees, apply deterministic substream rejection-resampling (<= 50 tries)
    # enforcing max_non_singleton_basal_branch <= 0.55 * root_depth_ky (singleton basal outgroup
    # leaves are exempt) so primary clades split early enough for realistic N00 identifiability.
    enforce_basal_cap = n >= _BALANCED_BASAL_MIN_LEAVES
    max_attempts = _BALANCED_BASAL_MAX_ATTEMPTS if enforce_basal_cap else 16
    basal_cap_ky = _MAX_NON_SINGLETON_BASAL_FRACTION * crown_age
    draft_root: _DraftNode | None = None
    best_key: tuple[int, float] | None = None

    for _ in range(max_attempts):
        forward_times = _sample_stadler_speciation_times(
            num_internal_nonroot=n - 2,
            crown_age=crown_age,
            birth_rate=float(config.birth_rate),
            death_rate=float(config.death_rate),
            min_terminal_age=delta,
            rng=rng,
        )
        candidate = _build_binary_draft_tree(n, crown_age, forward_times, rng)
        _apply_polytomies(
            candidate,
            polytomy_probability=float(config.polytomy_probability),
            max_polytomy_degree=int(config.max_polytomy_degree),
            min_branch_length_ky=delta,
            rng=rng,
        )
        satisfied = _enforce_min_branch_lengths(candidate, crown_age, delta)
        non_singleton_basal = [
            child.time_from_root_ky for child in candidate.children if not child.is_leaf
        ]
        max_basal = max(non_singleton_basal) if non_singleton_basal else 0.0
        basal_ok = (not enforce_basal_cap) or (max_basal <= basal_cap_ky + 1e-9)

        cand_key = (0 if satisfied else 1, max_basal)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            draft_root = candidate
        if satisfied and basal_ok:
            draft_root = candidate
            break

    assert draft_root is not None
    _canonicalize_child_order(draft_root)

    # Assign opaque, sortable node IDs in deterministic pre-order.
    draft_preorder: list[_DraftNode] = []

    def _collect_preorder(node: _DraftNode) -> None:
        draft_preorder.append(node)
        for child in node.children:
            _collect_preorder(child)

    _collect_preorder(draft_root)

    internal_drafts = [d for d in draft_preorder if not d.is_leaf]
    leaf_drafts = [d for d in draft_preorder if d.is_leaf]

    uid_to_id: dict[int, str] = {}
    for idx, node in enumerate(internal_drafts):
        uid_to_id[node.uid] = f"N{idx:02d}"
    for idx, node in enumerate(leaf_drafts, start=1):
        uid_to_id[node.uid] = f"L{idx:02d}"

    # Determine optional outgroup shift (preserving all ingroup branch durations identically).
    if config.include_outgroup:
        outgroup_offset = max(delta, _OUTGROUP_STEM_FRACTION * crown_age)
        total_depth = crown_age + outgroup_offset
        root_id = "N_SUPERROOT"
    else:
        outgroup_offset = 0.0
        total_depth = crown_age
        root_id = "N00"

    nodes: list[PhyloNode] = []
    edges: list[PhyloEdge] = []
    depth_by_id: dict[str, int] = {}

    if config.include_outgroup:
        depth_by_id["N_SUPERROOT"] = 0
        nodes.append(
            PhyloNode(
                node_id="N_SUPERROOT",
                parent_id=None,
                children_ids=("N00", "OUT01"),
                time_from_root_ky=0.0,
                is_leaf=False,
                is_root=True,
                is_outgroup=False,
                depth=0,
            )
        )

    # Emit ingroup nodes & edges in pre-order.
    for draft in draft_preorder:
        nid = uid_to_id[draft.uid]
        if draft.parent is None:
            parent_id = "N_SUPERROOT" if config.include_outgroup else None
            is_root = not config.include_outgroup
            depth = 1 if config.include_outgroup else 0
        else:
            parent_id = uid_to_id[draft.parent.uid]
            is_root = False
            depth = depth_by_id[parent_id] + 1
        depth_by_id[nid] = depth

        t_ky = total_depth if draft.is_leaf else (draft.time_from_root_ky + outgroup_offset)
        children_ids = tuple(uid_to_id[c.uid] for c in draft.children)

        nodes.append(
            PhyloNode(
                node_id=nid,
                parent_id=parent_id,
                children_ids=children_ids,
                time_from_root_ky=t_ky,
                is_leaf=draft.is_leaf,
                is_root=is_root,
                is_outgroup=False,
                depth=depth,
            )
        )
        if parent_id is not None:
            t_start = (
                0.0
                if draft.parent is None
                else (draft.parent.time_from_root_ky + outgroup_offset)
            )
            edges.append(
                PhyloEdge(
                    branch_id=f"{parent_id}->{nid}",
                    parent_id=parent_id,
                    child_id=nid,
                    t_start_ky=t_start,
                    t_end_ky=t_ky,
                    duration_ky=t_ky - t_start,
                    is_terminal=draft.is_leaf,
                    is_outgroup=False,
                )
            )

    outgroup_leaf_ids: tuple[str, ...] = ()
    if config.include_outgroup:
        outgroup_leaf_ids = ("OUT01",)
        nodes.append(
            PhyloNode(
                node_id="OUT01",
                parent_id="N_SUPERROOT",
                children_ids=(),
                time_from_root_ky=total_depth,
                is_leaf=True,
                is_root=False,
                is_outgroup=True,
                depth=1,
            )
        )
        edges.append(
            PhyloEdge(
                branch_id="N_SUPERROOT->OUT01",
                parent_id="N_SUPERROOT",
                child_id="OUT01",
                t_start_ky=0.0,
                t_end_ky=total_depth,
                duration_ky=total_depth,
                is_terminal=True,
                is_outgroup=True,
            )
        )

    ingroup_leaf_ids = tuple(uid_to_id[d.uid] for d in leaf_drafts)
    leaf_ids = ingroup_leaf_ids + outgroup_leaf_ids
    internal_node_ids = tuple(node.node_id for node in nodes if not node.is_leaf)

    return SimulatedPhylogeny(
        root_id=root_id,
        ingroup_root_id="N00",
        root_depth_ky=crown_age,
        total_depth_ky=total_depth,
        include_outgroup=config.include_outgroup,
        nodes=tuple(nodes),
        edges=tuple(edges),
        ingroup_leaf_ids=ingroup_leaf_ids,
        outgroup_leaf_ids=outgroup_leaf_ids,
        leaf_ids=leaf_ids,
        internal_node_ids=internal_node_ids,
    )


__all__ = [
    "PhyloEdge",
    "PhyloNode",
    "SimulatedPhylogeny",
    "simulate_phylogeny",
]
