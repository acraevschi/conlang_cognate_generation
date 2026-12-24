"""Bounded 2D Ornstein-Uhlenbeck habitat, island jumps, shifted lognormal clock, and contact kernel.

Implements SynthPhylo's internal-only spatial geography and rate model:
- Bounded 2D Ornstein-Uhlenbeck diffusion inside ``domain_radius`` on fine steps
  ``dt <= 0.05 ky`` with speciation-time island/barrier founder jumps.
- Contemporaneous median-normalized peer contact density yielding a scale-invariant
  isolation score ``s_i(t) in [0, 1]`` (fixing ``B10`` tree-size rate drift).
- Shifted correlated bivariate lognormal phonological & lexical branch clock
  multipliers ``(r_phon, r_lex)`` with optional mean-preserving tree normalization.
- Deterministic spatial contact kernel ``contact_weight`` and
  ``normalized_contact_factor`` for contemporaneous ``ContacTrees`` borrowing.
- Exact ``NodeGeographyTruth`` sidecar export (never leaked to blind CLDF).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Final, Literal

import numpy as np
from pydantic import Field, model_validator

from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    NonEmptyStr,
    NonNegFloat,
    PosFloat,
    SynthPhyloModel,
    UnitFloat,
)
from conlang_cognate_generation.schemas.config import BorrowingConfig, GeographyRateConfig
from conlang_cognate_generation.schemas.sidecars import NodeGeographyTruth
from conlang_cognate_generation.tree.phylo import PhyloEdge, SimulatedPhylogeny

DEFAULT_DT_KY: Final[float] = 0.05
MAX_DT_KY: Final[float] = 0.05
DEFAULT_BARRIER_MULTIPLIER: Final[float] = 4.5
MIN_BARRIER_MULTIPLIER: Final[float] = 4.0
DEFAULT_RATE_CORRELATION_RHO: Final[float] = 0.30

_SMALL_TREE_MEDIAN_FLOOR: Final[float] = 0.50
_GENERAL_MEDIAN_FLOOR: Final[float] = 0.25
_TIME_EPS: Final[float] = 1e-12


class BranchGeographyState(SynthPhyloModel):
    """Immutable 2D OU trajectory, isolation profile, and realized rates for one branch."""

    branch_id: NonEmptyStr
    parent_id: NonEmptyStr
    child_id: NonEmptyStr
    t_start_ky: NonNegFloat
    t_end_ky: PosFloat
    duration_ky: PosFloat
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    island_jump: bool = False
    is_island_barrier: bool = False
    island_group_id: NonEmptyStr | None = None
    mean_isolation_score: UnitFloat
    r_phon: PosFloat
    r_lex: PosFloat
    raw_r_phon: PosFloat
    raw_r_lex: PosFloat
    effective_phon_length_ky: PosFloat
    effective_lex_length_ky: PosFloat
    time_grid_ky: tuple[float, ...] = Field(min_length=2)
    x_trajectory: tuple[float, ...] = Field(min_length=2)
    y_trajectory: tuple[float, ...] = Field(min_length=2)
    isolation_trajectory: tuple[float, ...] = Field(min_length=2)
    start_prestige: float = 0.0
    end_prestige: float = 0.0
    mean_prestige: float = 0.0
    prestige_trajectory: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _validate_trajectories(self) -> BranchGeographyState:
        n_pts = len(self.time_grid_ky)
        if not self.prestige_trajectory:
            object.__setattr__(
                self,
                "prestige_trajectory",
                (float(self.start_prestige),) * n_pts,
            )
        if (
            len(self.x_trajectory) != n_pts
            or len(self.y_trajectory) != n_pts
            or len(self.isolation_trajectory) != n_pts
            or len(self.prestige_trajectory) != n_pts
        ):
            raise ValueError(
                f"BranchGeographyState {self.branch_id!r} trajectories must share identical length"
            )
        if self.island_jump and not self.is_island_barrier:
            raise ValueError(
                f"BranchGeographyState {self.branch_id!r} with island_jump=True must set is_island_barrier=True"
            )
        if self.is_island_barrier and self.island_group_id is None:
            raise ValueError(
                f"BranchGeographyState {self.branch_id!r} with is_island_barrier=True requires island_group_id"
            )
        return self


def _reflect_into_disk(x: float, y: float, radius: float) -> tuple[float, float]:
    """Smoothly reflect ``(x, y)`` radially into the closed disk of radius ``radius``."""
    r = math.hypot(x, y)
    if r <= radius or r == 0.0:
        return x, y
    period = 2.0 * radius
    rem = r % period
    r_new = (period - rem) if rem > radius else rem
    scale = r_new / r
    return x * scale, y * scale


def _barrier_floor(island_jump_distance: float) -> float:
    return max(1.0, 0.5 * island_jump_distance)


def _effective_distance_scalar(
    ax: float,
    ay: float,
    a_group: str | None,
    bx: float,
    by: float,
    b_group: str | None,
    *,
    barrier_multiplier: float,
    island_jump_distance: float,
) -> float:
    d_euclid = math.hypot(ax - bx, ay - by)
    if a_group != b_group and (a_group is not None or b_group is not None):
        return barrier_multiplier * max(d_euclid, _barrier_floor(island_jump_distance))
    return d_euclid


def _interp_branch_xy(
    times: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    t_ky: float,
) -> tuple[float, float]:
    if t_ky <= float(times[0]):
        return float(xs[0]), float(ys[0])
    if t_ky >= float(times[-1]):
        return float(xs[-1]), float(ys[-1])
    return float(np.interp(t_ky, times, xs)), float(np.interp(t_ky, times, ys))


@dataclass(frozen=True)
class SimulatedGeography:
    """Immutable simulated 2D habitat, shifted rate clock, and deterministic contact kernel."""

    phylogeny: SimulatedPhylogeny
    geo_config: GeographyRateConfig
    borrowing_config: BorrowingConfig
    dt_ky: float
    barrier_multiplier: float
    rate_correlation_rho: float
    branches: tuple[BranchGeographyState, ...]
    _by_branch_id: dict[str, BranchGeographyState] = field(init=False, repr=False, compare=False)
    _by_child_id: dict[str, BranchGeographyState] = field(init=False, repr=False, compare=False)
    _time_arrays: dict[str, np.ndarray] = field(init=False, repr=False, compare=False)
    _x_arrays: dict[str, np.ndarray] = field(init=False, repr=False, compare=False)
    _y_arrays: dict[str, np.ndarray] = field(init=False, repr=False, compare=False)
    _iso_arrays: dict[str, np.ndarray] = field(init=False, repr=False, compare=False)
    _prestige_arrays: dict[str, np.ndarray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_branch = {b.branch_id: b for b in self.branches}
        by_child = {b.child_id: b for b in self.branches}
        time_arrays = {b.branch_id: np.asarray(b.time_grid_ky, dtype=np.float64) for b in self.branches}
        x_arrays = {b.branch_id: np.asarray(b.x_trajectory, dtype=np.float64) for b in self.branches}
        y_arrays = {b.branch_id: np.asarray(b.y_trajectory, dtype=np.float64) for b in self.branches}
        iso_arrays = {
            b.branch_id: np.asarray(b.isolation_trajectory, dtype=np.float64) for b in self.branches
        }
        prestige_arrays = {
            b.branch_id: np.asarray(b.prestige_trajectory, dtype=np.float64) for b in self.branches
        }
        object.__setattr__(self, "_by_branch_id", by_branch)
        object.__setattr__(self, "_by_child_id", by_child)
        object.__setattr__(self, "_time_arrays", time_arrays)
        object.__setattr__(self, "_x_arrays", x_arrays)
        object.__setattr__(self, "_y_arrays", y_arrays)
        object.__setattr__(self, "_iso_arrays", iso_arrays)
        object.__setattr__(self, "_prestige_arrays", prestige_arrays)

    def branch(self, branch_or_node_id: str) -> BranchGeographyState:
        """Resolve a ``BranchGeographyState`` by ``branch_id`` or child ``node_id``."""
        if branch_or_node_id in self._by_branch_id:
            return self._by_branch_id[branch_or_node_id]
        if branch_or_node_id in self._by_child_id:
            return self._by_child_id[branch_or_node_id]
        raise KeyError(f"Unknown branch_id or child node_id: {branch_or_node_id!r}")

    def _is_branch_active(self, b: BranchGeographyState, t_ky: float) -> bool:
        if t_ky < -_TIME_EPS or t_ky > self.phylogeny.total_depth_ky + _TIME_EPS:
            return False
        t_clamped = min(max(float(t_ky), 0.0), self.phylogeny.total_depth_ky)
        if abs(t_clamped - self.phylogeny.total_depth_ky) <= _TIME_EPS:
            return self.phylogeny.edge(b.branch_id).is_terminal
        return (b.t_start_ky - _TIME_EPS) <= t_clamped < (b.t_end_ky - _TIME_EPS)

    def position_at(self, branch_or_node_id: str, t_ky: float) -> tuple[float, float]:
        """Return interpolated 2D coordinates ``(x, y)`` of a branch at calendar time ``t_ky``."""
        state = self.branch(branch_or_node_id)
        if t_ky < state.t_start_ky - _TIME_EPS or t_ky > state.t_end_ky + _TIME_EPS:
            raise ValueError(
                f"Branch {state.branch_id!r} spans [{state.t_start_ky}, {state.t_end_ky}], "
                f"cannot query position at t_ky={t_ky}"
            )
        return _interp_branch_xy(
            self._time_arrays[state.branch_id],
            self._x_arrays[state.branch_id],
            self._y_arrays[state.branch_id],
            float(t_ky),
        )

    def isolation_score_at(self, branch_or_node_id: str, t_ky: float) -> float:
        """Return interpolated isolation score ``s_i(t) in [0, 1]`` at ``t_ky``."""
        state = self.branch(branch_or_node_id)
        if t_ky < state.t_start_ky - _TIME_EPS or t_ky > state.t_end_ky + _TIME_EPS:
            raise ValueError(
                f"Branch {state.branch_id!r} spans [{state.t_start_ky}, {state.t_end_ky}], "
                f"cannot query isolation score at t_ky={t_ky}"
            )
        val = float(
            np.interp(
                float(t_ky),
                self._time_arrays[state.branch_id],
                self._iso_arrays[state.branch_id],
            )
        )
        return min(1.0, max(0.0, val))

    def prestige_at(self, branch_id: str, t_ky: float) -> float:
        """Return interpolated prestige score in ``[-2.5, 2.5]`` at ``t_ky``."""
        state = self.branch(branch_id)
        if t_ky < state.t_start_ky - _TIME_EPS or t_ky > state.t_end_ky + _TIME_EPS:
            raise ValueError(
                f"Branch {state.branch_id!r} spans [{state.t_start_ky}, {state.t_end_ky}], "
                f"cannot query prestige at t_ky={t_ky}"
            )
        val = float(
            np.interp(
                float(t_ky),
                self._time_arrays[state.branch_id],
                self._prestige_arrays[state.branch_id],
            )
        )
        return min(2.5, max(-2.5, val))

    def effective_distance(self, branch_a: str, branch_b: str, t_ky: float) -> float:
        """Return barrier-adjusted effective spatial distance between two branches at ``t_ky``."""
        a = self.branch(branch_a)
        b = self.branch(branch_b)
        ax, ay = self.position_at(a.branch_id, t_ky)
        bx, by = self.position_at(b.branch_id, t_ky)
        return _effective_distance_scalar(
            ax,
            ay,
            a.island_group_id,
            bx,
            by,
            b.island_group_id,
            barrier_multiplier=self.barrier_multiplier,
            island_jump_distance=float(self.geo_config.island_jump_distance),
        )

    def contact_weight(
        self,
        donor_branch_id: str,
        recipient_branch_id: str,
        t_ky: float,
    ) -> float:
        """Deterministic pairwise spatial contact weight in ``[0, 1]`` for ``ContacTrees`` borrowing.

        Returns ``0.0`` if donor == recipient or if either lineage is not alive
        at ``t_ky``. Island barriers deterministically scale effective distance
        by ``barrier_multiplier >= 4.0``, driving contact weight near zero.
        """
        donor = self.branch(donor_branch_id)
        recipient = self.branch(recipient_branch_id)
        if donor.branch_id == recipient.branch_id:
            return 0.0
        if not (self._is_branch_active(donor, t_ky) and self._is_branch_active(recipient, t_ky)):
            return 0.0

        d_eff = self.effective_distance(donor.branch_id, recipient.branch_id, t_ky)
        scale = float(self.borrowing_config.spatial_decay_scale)
        eff_sigma = max(1e-6, 0.52 * scale)
        return math.exp(-(d_eff * d_eff) / (2.0 * eff_sigma * eff_sigma))

    def donor_contact_weights(
        self,
        recipient_branch_id: str,
        t_ky: float,
    ) -> dict[str, float]:
        """Return ``{donor_branch_id: contact_weight}`` for all contemporaneous peers at ``t_ky``.

        Applies asymmetric donor-prestige modulation
        ``exp(alpha_prestige * clip(P_D(t) - P_R(t), -2.5, 2.5))`` when
        ``borrowing_config.prestige_asymmetry_strength > 0``.
        """
        recipient = self.branch(recipient_branch_id)
        if not self._is_branch_active(recipient, t_ky):
            return {}
        active = self.phylogeny.active_branches_at(t_ky)
        alpha_prestige = float(self.borrowing_config.prestige_asymmetry_strength)
        if alpha_prestige == 0.0:
            return {
                edge.branch_id: self.contact_weight(edge.branch_id, recipient.branch_id, t_ky)
                for edge in active
                if edge.branch_id != recipient.branch_id
            }
        p_recip = self.prestige_at(recipient.branch_id, t_ky)
        weights: dict[str, float] = {}
        for edge in active:
            if edge.branch_id == recipient.branch_id:
                continue
            w_spatial = self.contact_weight(edge.branch_id, recipient.branch_id, t_ky)
            p_donor = self.prestige_at(edge.branch_id, t_ky)
            diff = min(2.5, max(-2.5, p_donor - p_recip))
            weights[edge.branch_id] = w_spatial * math.exp(alpha_prestige * diff)
        return weights

    def normalized_contact_factor(self, branch_id: str, t_ky: float) -> float:
        """Scale-invariant contemporaneous contact modulation factor for ``ContacTrees`` borrowing.

        Defined as ``W_i(t) / max(median_k W_k(t), floor)`` where ``W_i(t)`` is
        the sum of ``contact_weight(j, i, t)`` across contemporaneous peers ``j``.
        Typical mainland branches stay near ``1.0`` independent of tree size,
        contact hubs rise above ``1.0``, and island-barrier lineages collapse
        deterministically near ``0.0``.
        """
        target = self.branch(branch_id)
        if not self._is_branch_active(target, t_ky):
            return 0.0
        active = self.phylogeny.active_branches_at(t_ky)
        k = len(active)
        if k < 2:
            return 0.0

        active_states = [self._by_branch_id[edge.branch_id] for edge in active]
        coords = np.array(
            [
                _interp_branch_xy(
                    self._time_arrays[st.branch_id],
                    self._x_arrays[st.branch_id],
                    self._y_arrays[st.branch_id],
                    float(t_ky),
                )
                for st in active_states
            ],
            dtype=np.float64,
        )
        groups = [st.island_group_id for st in active_states]
        scale = float(self.borrowing_config.spatial_decay_scale)
        densities = _compute_slice_contact_densities(
            coords=coords,
            island_groups=groups,
            bandwidth=scale,
            barrier_multiplier=self.barrier_multiplier,
            island_jump_distance=float(self.geo_config.island_jump_distance),
        )
        floor = _SMALL_TREE_MEDIAN_FLOOR if k <= 2 else _GENERAL_MEDIAN_FLOOR
        denom = max(float(np.median(densities)), floor)
        target_idx = next(
            idx for idx, st in enumerate(active_states) if st.branch_id == target.branch_id
        )
        return float(densities[target_idx] / denom)

    def effective_branch_lengths(
        self,
        kind: Literal["phon", "lex"] = "phon",
    ) -> dict[str, float]:
        """Return ``{branch_id: duration_ky * r_{kind}}`` for clock-scaled Newick export."""
        if kind == "phon":
            return {b.branch_id: b.effective_phon_length_ky for b in self.branches}
        if kind == "lex":
            return {b.branch_id: b.effective_lex_length_ky for b in self.branches}
        raise ValueError(f"kind must be 'phon' or 'lex', got {kind!r}")

    def to_geography_truth(self) -> tuple[NodeGeographyTruth, ...]:
        """Export internal-only ``NodeGeographyTruth`` records for ``truth/proto_lexicons.json``."""
        records: list[NodeGeographyTruth] = []
        for node in self.phylogeny.preorder_nodes():
            if node.is_root:
                records.append(
                    NodeGeographyTruth(
                        node_id=node.node_id,
                        time_from_root_ky=node.time_from_root_ky,
                        x=0.0,
                        y=0.0,
                        isolation_score=0.0,
                        branch_rate_multiplier=1.0,
                        island_jump=False,
                        prestige_score=0.0,
                    )
                )
            else:
                st = self._by_child_id[node.node_id]
                records.append(
                    NodeGeographyTruth(
                        node_id=node.node_id,
                        time_from_root_ky=node.time_from_root_ky,
                        x=st.end_x,
                        y=st.end_y,
                        isolation_score=st.mean_isolation_score,
                        branch_rate_multiplier=st.r_phon,
                        island_jump=st.island_jump,
                        prestige_score=round(st.end_prestige, 4),
                    )
                )
        return tuple(records)


def _compute_slice_contact_densities(
    *,
    coords: np.ndarray,
    island_groups: list[str | None],
    bandwidth: float,
    barrier_multiplier: float,
    island_jump_distance: float,
) -> np.ndarray:
    """Vectorized contemporaneous contact density ``C_i(t)`` for ``K`` active lineages."""
    k = coords.shape[0]
    if k < 2:
        return np.zeros(k, dtype=np.float64)

    diff = coords[:, None, :] - coords[None, :, :]
    d_euclid = np.hypot(diff[:, :, 0], diff[:, :, 1])

    # Encode island groups to integer IDs (-1 for mainland, >= 0 for unique island).
    group_map: dict[str, int] = {}
    group_codes = np.full(k, -1, dtype=np.int64)
    for idx, grp in enumerate(island_groups):
        if grp is not None:
            code = group_map.setdefault(grp, len(group_map))
            group_codes[idx] = code

    is_island = group_codes >= 0
    separated = (group_codes[:, None] != group_codes[None, :]) & (
        is_island[:, None] | is_island[None, :]
    )

    if np.any(separated):
        floor = _barrier_floor(island_jump_distance)
        d_eff = np.where(separated, barrier_multiplier * np.maximum(d_euclid, floor), d_euclid)
    else:
        d_eff = d_euclid

    eff_sigma = max(1e-6, 0.52 * float(bandwidth))
    kernel = np.exp(-(d_eff * d_eff) / (2.0 * eff_sigma * eff_sigma))
    np.fill_diagonal(kernel, 0.0)
    return np.sum(kernel, axis=1)


def _simulate_branch_ou_path(
    edge: PhyloEdge,
    *,
    parent_x: float,
    parent_y: float,
    parent_anchor: tuple[float, float],
    parent_island_group: str | None,
    geo_config: GeographyRateConfig,
    dt_ky: float,
    rng: np.random.Generator,
    forced_island_jump: bool | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
    str | None,
    tuple[float, float],
]:
    """Simulate one branch's bounded 2D OU path with optional speciation-time island jump."""
    ou_theta = float(geo_config.ou_theta)
    ou_sigma = float(geo_config.ou_sigma)
    domain_radius = float(geo_config.domain_radius)
    jump_prob = float(geo_config.island_jump_probability)
    jump_dist = float(geo_config.island_jump_distance)

    # Prevent secondary child island_jump re-splits inside an existing island_group so
    # sisters on the same archipelago remain in one shared island_group.
    if parent_island_group is not None:
        did_jump = False
    elif forced_island_jump is not None:
        did_jump = bool(forced_island_jump) and jump_dist > 0.0
    else:
        did_jump = jump_prob > 0.0 and jump_dist > 0.0 and float(rng.random()) < jump_prob
    if did_jump:
        r_p = math.hypot(parent_x, parent_y)
        if r_p > 1e-9:
            theta = math.atan2(parent_y, parent_x) + float(rng.uniform(-math.pi / 6.0, math.pi / 6.0))
        else:
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
        r_new = min(r_p + jump_dist, 0.98 * domain_radius)
        x = r_new * math.cos(theta)
        y = r_new * math.sin(theta)
        island_group: str | None = edge.branch_id
        anchor = (x, y)
    else:
        x = parent_x
        y = parent_y
        island_group = parent_island_group
        anchor = parent_anchor

    n_steps = max(1, math.ceil(edge.duration_ky / dt_ky))
    t_grid = np.linspace(edge.t_start_ky, edge.t_end_ky, n_steps + 1, dtype=np.float64)
    step_dt = edge.duration_ky / n_steps
    if ou_theta > 0.0:
        decay = math.exp(-ou_theta * step_dt)
        step_std = ou_sigma * math.sqrt(-math.expm1(-2.0 * ou_theta * step_dt) / (2.0 * ou_theta))
    else:
        decay = 1.0
        step_std = ou_sigma * math.sqrt(step_dt)

    xs = np.empty(n_steps + 1, dtype=np.float64)
    ys = np.empty(n_steps + 1, dtype=np.float64)
    xs[0] = x
    ys[0] = y

    z_draws = rng.standard_normal((n_steps, 2))
    ax, ay = anchor
    for step_idx in range(n_steps):
        x = ax + (x - ax) * decay + step_std * float(z_draws[step_idx, 0])
        y = ay + (y - ay) * decay + step_std * float(z_draws[step_idx, 1])
        x, y = _reflect_into_disk(x, y, domain_radius)
        xs[step_idx + 1] = x
        ys[step_idx + 1] = y

    return t_grid, xs, ys, did_jump, island_group, anchor


def simulate_geography(
    phylogeny: SimulatedPhylogeny,
    geo_config: GeographyRateConfig,
    seed_hierarchy: SeedHierarchy,
    *,
    borrowing_config: BorrowingConfig | None = None,
    dt_ky: float = DEFAULT_DT_KY,
    barrier_multiplier: float = DEFAULT_BARRIER_MULTIPLIER,
    rate_correlation_rho: float = DEFAULT_RATE_CORRELATION_RHO,
) -> SimulatedGeography:
    """Simulate 2D OU geography, island isolation, shifted branch rates, and contact kernel.

    Uses strictly ``seed_hierarchy.branch_generator("geography", ...)`` streams
    so geography and rate draws are 100% CRN-independent of ``"tree"``,
    ``"borrowing"``, and all other simulation subsystems.
    """
    if dt_ky <= 0.0 or dt_ky > MAX_DT_KY + 1e-12:
        raise ValueError(f"dt_ky must be in (0, {MAX_DT_KY}], got {dt_ky}")
    if barrier_multiplier < MIN_BARRIER_MULTIPLIER:
        raise ValueError(
            f"barrier_multiplier must be >= {MIN_BARRIER_MULTIPLIER}, got {barrier_multiplier}"
        )
    if not (-1.0 < rate_correlation_rho < 1.0):
        raise ValueError(
            f"rate_correlation_rho must be strictly in (-1, 1), got {rate_correlation_rho}"
        )

    effective_borrowing = borrowing_config if borrowing_config is not None else BorrowingConfig()

    # Step 1: Evolve 2D OU coordinates & speciation-time island jumps top-down along every branch.
    node_end_xy: dict[str, tuple[float, float]] = {phylogeny.root_id: (0.0, 0.0)}
    node_anchor: dict[str, tuple[float, float]] = {phylogeny.root_id: (0.0, 0.0)}
    node_island_group: dict[str, str | None] = {phylogeny.root_id: None}

    branch_t_grids: dict[str, np.ndarray] = {}
    branch_x_trajs: dict[str, np.ndarray] = {}
    branch_y_trajs: dict[str, np.ndarray] = {}
    branch_did_jump: dict[str, bool] = {}
    branch_island_group: dict[str, str | None] = {}

    # Identify optional deterministic basal island isolate branch (e.g., icelandic_isolate):
    # earliest-diverging singleton leaf or smallest basal clade directly off ingroup root.
    basal_isolate_branch_id: str | None = None
    if (
        bool(getattr(geo_config, "basal_island_isolate", False))
        and float(geo_config.island_jump_probability) > 0.0
        and float(geo_config.island_jump_distance) > 0.0
    ):
        basal_edges = phylogeny.outgoing_edges(phylogeny.ingroup_root_id)
        if basal_edges:
            target_basal = min(
                basal_edges,
                key=lambda e: (
                    len(phylogeny.descendant_leaves(e.child_id)),
                    0 if e.is_terminal else 1,
                    -e.duration_ky,
                    e.branch_id,
                ),
            )
            basal_isolate_branch_id = target_basal.branch_id

    for edge in phylogeny.preorder_edges():
        px, py = node_end_xy[edge.parent_id]
        p_anchor = node_anchor[edge.parent_id]
        p_group = node_island_group[edge.parent_id]
        rng_ou = seed_hierarchy.branch_generator(
            "geography",
            branch_id=edge.branch_id,
            subkey="ou_path",
        )
        forced_jump: bool | None = None
        if basal_isolate_branch_id is not None:
            forced_jump = edge.branch_id == basal_isolate_branch_id
        t_grid, xs, ys, did_jump, island_group, anchor = _simulate_branch_ou_path(
            edge,
            parent_x=px,
            parent_y=py,
            parent_anchor=p_anchor,
            parent_island_group=p_group,
            geo_config=geo_config,
            dt_ky=dt_ky,
            rng=rng_ou,
            forced_island_jump=forced_jump,
        )
        branch_t_grids[edge.branch_id] = t_grid
        branch_x_trajs[edge.branch_id] = xs
        branch_y_trajs[edge.branch_id] = ys
        branch_did_jump[edge.branch_id] = did_jump
        branch_island_group[edge.branch_id] = island_group

        node_end_xy[edge.child_id] = (float(xs[-1]), float(ys[-1]))
        node_anchor[edge.child_id] = anchor
        node_island_group[edge.child_id] = island_group

    # Step 2: Build global contemporaneous evaluation time slices (spacing <= dt_ky + split boundaries).
    total_depth = float(phylogeny.total_depth_ky)
    n_global = max(2, math.ceil(total_depth / dt_ky))
    raw_eval_times: list[float] = list(np.linspace(0.0, total_depth, n_global + 1, dtype=np.float64))
    for edge in phylogeny.edges:
        raw_eval_times.append(float(edge.t_start_ky))
        if edge.is_terminal:
            raw_eval_times.append(total_depth)
        else:
            pre_split = max(edge.t_start_ky, edge.t_end_ky - min(1e-7, 0.01 * edge.duration_ky))
            raw_eval_times.append(pre_split)

    raw_eval_times.sort()
    eval_times: list[float] = []
    for t_val in raw_eval_times:
        if not eval_times or (t_val - eval_times[-1]) > 1e-10:
            eval_times.append(t_val)

    # Accumulate (t, s_i(t)) samples per branch across all contemporaneous time slices.
    branch_iso_samples_t: dict[str, list[float]] = {e.branch_id: [] for e in phylogeny.edges}
    branch_iso_samples_s: dict[str, list[float]] = {e.branch_id: [] for e in phylogeny.edges}
    contact_bandwidth = float(geo_config.contact_bandwidth)
    jump_distance = float(geo_config.island_jump_distance)

    for t_val in eval_times:
        active = phylogeny.active_branches_at(t_val)
        k = len(active)
        if k < 2:
            for edge in active:
                branch_iso_samples_t[edge.branch_id].append(t_val)
                s_solo = 1.0 if branch_island_group[edge.branch_id] is not None else 0.0
                branch_iso_samples_s[edge.branch_id].append(s_solo)
            continue

        coords = np.array(
            [
                _interp_branch_xy(
                    branch_t_grids[edge.branch_id],
                    branch_x_trajs[edge.branch_id],
                    branch_y_trajs[edge.branch_id],
                    t_val,
                )
                for edge in active
            ],
            dtype=np.float64,
        )
        groups = [branch_island_group[edge.branch_id] for edge in active]
        densities = _compute_slice_contact_densities(
            coords=coords,
            island_groups=groups,
            bandwidth=contact_bandwidth,
            barrier_multiplier=barrier_multiplier,
            island_jump_distance=jump_distance,
        )
        floor = _SMALL_TREE_MEDIAN_FLOOR if k <= 2 else _GENERAL_MEDIAN_FLOOR
        median_c = max(float(np.median(densities)), floor)
        iso_scores = np.exp(-densities / median_c)

        mainland_count = sum(1 for g in groups if g is None)
        has_island_peer = any(g is not None for g in groups)

        for idx, edge in enumerate(active):
            if groups[idx] is None and mainland_count == 1 and has_island_peer:
                # Sole remaining mainland trunk whose contemporaneous sister(s) jumped to an
                # island (e.g. basal N00->L06 island + N00->N01 mainland): staying on the
                # mainland is baseline, NOT island isolation!
                s_val = 0.0
            else:
                s_val = min(1.0, max(0.0, float(iso_scores[idx])))
            branch_iso_samples_t[edge.branch_id].append(t_val)
            branch_iso_samples_s[edge.branch_id].append(s_val)

    # Step 3: Compute time-averaged branch isolation score s_bar_e & shifted correlated lognormal rates.
    mean_iso_by_branch: dict[str, float] = {}
    iso_traj_by_branch: dict[str, np.ndarray] = {}
    raw_phon_by_branch: dict[str, float] = {}
    raw_lex_by_branch: dict[str, float] = {}

    mu_0 = float(geo_config.mu_0)
    beta_iso = float(geo_config.beta_iso)
    sigma_clock = float(geo_config.sigma_clock)
    rho = float(rate_correlation_rho)
    sqrt_one_minus_rho2 = math.sqrt(1.0 - rho * rho)

    for edge in phylogeny.preorder_edges():
        bid = edge.branch_id
        s_times = np.asarray(branch_iso_samples_t[bid], dtype=np.float64)
        s_vals = np.asarray(branch_iso_samples_s[bid], dtype=np.float64)
        if len(s_times) >= 2 and (s_times[-1] - s_times[0]) > _TIME_EPS:
            integral = float(np.trapezoid(s_vals, s_times))
            mean_iso = integral / float(s_times[-1] - s_times[0])
        elif len(s_vals) >= 1:
            mean_iso = float(np.mean(s_vals))
        else:
            mean_iso = 1.0
        mean_iso = min(1.0, max(0.0, mean_iso))
        mean_iso_by_branch[bid] = mean_iso

        local_t = branch_t_grids[bid]
        if len(s_times) >= 1:
            iso_traj = np.clip(np.interp(local_t, s_times, s_vals), 0.0, 1.0)
        else:
            iso_traj = np.full_like(local_t, mean_iso)
        iso_traj_by_branch[bid] = iso_traj

        rng_rate = seed_hierarchy.branch_generator(
            "geography",
            branch_id=bid,
            subkey="clock_rate",
        )
        z1, z2 = rng_rate.standard_normal(2)
        z_phon = float(z1)
        loc = mu_0 - beta_iso * mean_iso
        if (
            basal_isolate_branch_id is not None
            and branch_island_group[bid] == basal_isolate_branch_id
        ):
            # Conservative Icelandic-isolate phonological & lexical-replacement clock (~0.20-0.35x).
            z_lex = float(rho * z1 + sqrt_one_minus_rho2 * z2)
            raw_phon_by_branch[bid] = min(0.35, max(0.20, math.exp(math.log(0.27) + 0.14 * z_phon)))
            raw_lex_by_branch[bid] = min(0.35, max(0.20, math.exp(math.log(0.27) + 0.14 * z_lex)))
            continue
        raw_phon_by_branch[bid] = math.exp(loc + sigma_clock * z_phon)

        epoch_ky = float(getattr(geo_config, "piecewise_rate_epoch_ky", 1.25))
        piecewise_threshold = max(1.5, epoch_ky)
        # Calibration note (M8): Crossing ``duration_ky > piecewise_threshold`` intentionally
        # introduces a discrete 1/k_epochs variance step-down for ``raw_lex_by_branch``
        # (starting at k_epochs >= 2) while ``raw_phon_by_branch`` stays single-epoch. This
        # preserves exact marginal expectation E[raw_r_lex] and exact Corr(z_phon, mean(y_epochs)) = rho.
        if edge.duration_ky > piecewise_threshold and epoch_ky > 0.0:
            k_epochs = max(2, math.ceil(edge.duration_ky / epoch_ky))
            # Partition long branches into k_epochs sub-epochs so extreme lexical rate draws
            # mean-revert across millennia (~1/sqrt(k) tail damping) while preserving exact
            # correlation rho with z_phon and identical marginal expectation E[raw_r_lex].
            xi = rng_rate.standard_normal(k_epochs)
            x_epochs = (z_phon / math.sqrt(k_epochs)) + (xi - float(np.mean(xi)))
            w_epochs = np.empty(k_epochs, dtype=np.float64)
            w_epochs[0] = float(z2)
            if k_epochs > 1:
                w_epochs[1:] = rng_rate.standard_normal(k_epochs - 1)
            y_epochs = rho * x_epochs + sqrt_one_minus_rho2 * w_epochs
            raw_lex_by_branch[bid] = float(np.mean(np.exp(loc + sigma_clock * y_epochs)))
        else:
            z_lex = float(rho * z1 + sqrt_one_minus_rho2 * z2)
            raw_lex_by_branch[bid] = math.exp(loc + sigma_clock * z_lex)

    # Optional mean-preserving normalization (computed over non-island mainland ingroup branches
    # so conservative is_island_barrier branches never inflate mainland sister trunks to 1.5-1.9x).
    has_mainland_ingroup = False
    if geo_config.mean_preserving_rate_norm:
        mainland_ingroup_bids = [
            e.branch_id
            for e in phylogeny.edges
            if (
                not e.is_outgroup
                and e.parent_id != "N_SUPERROOT"
                and branch_island_group[e.branch_id] is None
            )
        ]
        has_mainland_ingroup = bool(mainland_ingroup_bids)
        ingroup_bids = [
            e.branch_id
            for e in phylogeny.edges
            if (not e.is_outgroup and e.parent_id != "N_SUPERROOT")
        ]
        norm_bids = (
            mainland_ingroup_bids
            if mainland_ingroup_bids
            else (ingroup_bids if ingroup_bids else [e.branch_id for e in phylogeny.edges])
        )
        target_mean = math.exp(mu_0)
        mean_raw_phon = float(np.mean([raw_phon_by_branch[bid] for bid in norm_bids]))
        mean_raw_lex = float(np.mean([raw_lex_by_branch[bid] for bid in norm_bids]))
        scale_phon = target_mean / mean_raw_phon
        scale_lex = target_mean / mean_raw_lex
    else:
        scale_phon = 1.0
        scale_lex = 1.0

    # Step 4: Evolve bounded 1D OU prestige along each branch using a dedicated RNG stream.
    sigma_p = float(geo_config.prestige_drift_sigma)
    node_end_prestige: dict[str, float] = {phylogeny.root_id: 0.0}
    prestige_traj_by_branch: dict[str, np.ndarray] = {}
    mean_prestige_by_branch: dict[str, float] = {}

    for edge in phylogeny.preorder_edges():
        bid = edge.branch_id
        t_grid = branch_t_grids[bid]
        n_pts = len(t_grid)
        n_steps = n_pts - 1
        p = min(2.5, max(-2.5, float(node_end_prestige[edge.parent_id])))
        rng_prestige = seed_hierarchy.branch_generator(
            "geography",
            branch_id=bid,
            subkey="prestige",
        )
        z_p = rng_prestige.standard_normal(n_steps)
        p_traj = np.empty(n_pts, dtype=np.float64)
        p_traj[0] = p
        for step_idx in range(n_steps):
            dt = float(t_grid[step_idx + 1] - t_grid[step_idx])
            p_next = p + (-0.30 * p) * dt + sigma_p * math.sqrt(dt) * float(z_p[step_idx])
            p = min(2.5, max(-2.5, p_next))
            p_traj[step_idx + 1] = p

        prestige_traj_by_branch[bid] = p_traj
        node_end_prestige[edge.child_id] = float(p_traj[-1])
        if n_pts >= 2 and (t_grid[-1] - t_grid[0]) > _TIME_EPS:
            mean_p = float(np.trapezoid(p_traj, t_grid) / (t_grid[-1] - t_grid[0]))
        else:
            mean_p = float(np.mean(p_traj))
        mean_prestige_by_branch[bid] = min(2.5, max(-2.5, mean_p))

    branch_states: list[BranchGeographyState] = []
    for edge in phylogeny.preorder_edges():
        bid = edge.branch_id
        t_grid = branch_t_grids[bid]
        xs = branch_x_trajs[bid]
        ys = branch_y_trajs[bid]
        iso_traj = iso_traj_by_branch[bid]
        p_traj = prestige_traj_by_branch[bid]
        raw_r_phon = raw_phon_by_branch[bid]
        raw_r_lex = raw_lex_by_branch[bid]
        island_group = branch_island_group[bid]
        if island_group is not None and has_mainland_ingroup:
            r_phon = raw_r_phon
            r_lex = raw_r_lex
        else:
            r_phon = raw_r_phon * scale_phon
            r_lex = raw_r_lex * scale_lex

        branch_states.append(
            BranchGeographyState(
                branch_id=bid,
                parent_id=edge.parent_id,
                child_id=edge.child_id,
                t_start_ky=edge.t_start_ky,
                t_end_ky=edge.t_end_ky,
                duration_ky=edge.duration_ky,
                start_x=float(xs[0]),
                start_y=float(ys[0]),
                end_x=float(xs[-1]),
                end_y=float(ys[-1]),
                island_jump=branch_did_jump[bid],
                is_island_barrier=island_group is not None,
                island_group_id=island_group,
                mean_isolation_score=mean_iso_by_branch[bid],
                r_phon=r_phon,
                r_lex=r_lex,
                raw_r_phon=raw_r_phon,
                raw_r_lex=raw_r_lex,
                effective_phon_length_ky=edge.duration_ky * r_phon,
                effective_lex_length_ky=edge.duration_ky * r_lex,
                time_grid_ky=tuple(float(v) for v in t_grid),
                x_trajectory=tuple(float(v) for v in xs),
                y_trajectory=tuple(float(v) for v in ys),
                isolation_trajectory=tuple(float(v) for v in iso_traj),
                start_prestige=float(p_traj[0]),
                end_prestige=float(p_traj[-1]),
                mean_prestige=mean_prestige_by_branch[bid],
                prestige_trajectory=tuple(float(v) for v in p_traj),
            )
        )

    return SimulatedGeography(
        phylogeny=phylogeny,
        geo_config=geo_config,
        borrowing_config=effective_borrowing,
        dt_ky=float(dt_ky),
        barrier_multiplier=float(barrier_multiplier),
        rate_correlation_rho=rho,
        branches=tuple(branch_states),
    )


__all__ = [
    "DEFAULT_BARRIER_MULTIPLIER",
    "DEFAULT_DT_KY",
    "DEFAULT_RATE_CORRELATION_RHO",
    "MAX_DT_KY",
    "MIN_BARRIER_MULTIPLIER",
    "BranchGeographyState",
    "SimulatedGeography",
    "simulate_geography",
]
