"""Comprehensive tests for conditioned birth-death phylogenies, 2D OU geography, shifted clocks, and contact kernels."""

from __future__ import annotations

import math

import newick
import numpy as np
import pytest

from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas import (
    BorrowingConfig,
    GeographyRateConfig,
    NodeGeographyTruth,
    PresetName,
    ProtoLexiconTruthFile,
    SimulationConfig,
    TreeConfig,
)
from conlang_cognate_generation.schemas.common import SAFE_IDENTIFIER_RE
from conlang_cognate_generation.tree import (
    MAX_DT_KY,
    BranchGeographyState,
    SimulatedGeography,
    SimulatedPhylogeny,
    simulate_geography,
    simulate_phylogeny,
)


# ---------------------------------------------------------------------------
# 1. Phylogeny Generation: Leaf Counts, Ultrametricity, Birth-Death Regimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_leaves", [3, 6, 12, 40, 120])
def test_phylogeny_exact_leaf_counts_and_ultrametricity(num_leaves: int) -> None:
    cfg = TreeConfig(
        num_leaves=num_leaves,
        root_depth_ky=4.0,
        polytomy_probability=0.08,
        min_branch_length_ky=0.10,
    )
    phylo = simulate_phylogeny(cfg, SeedHierarchy(master_seed=100 + num_leaves))

    assert isinstance(phylo, SimulatedPhylogeny)
    assert phylo.root_id == "N00"
    assert phylo.ingroup_root_id == "N00"
    assert len(phylo.ingroup_leaf_ids) == num_leaves
    assert len(phylo.leaf_ids) == num_leaves
    assert phylo.outgroup_leaf_ids == ()
    assert len(phylo.edges) == len(phylo.nodes) - 1

    for node in phylo.nodes:
        assert SAFE_IDENTIFIER_RE.match(node.node_id)
        if node.is_leaf:
            assert node.node_id.startswith("L")
            assert math.isclose(node.time_from_root_ky, cfg.root_depth_ky, abs_tol=1e-9)
        else:
            assert node.node_id.startswith("N")
            assert 0.0 <= node.time_from_root_ky < cfg.root_depth_ky

    for edge in phylo.edges:
        assert edge.duration_ky > 0.0
        assert math.isclose(edge.duration_ky, edge.t_end_ky - edge.t_start_ky, abs_tol=1e-9)
        assert edge.duration_ky >= cfg.min_branch_length_ky - 1e-9


@pytest.mark.parametrize(
    ("birth_rate", "death_rate"),
    [
        (0.8, 0.0),  # Pure birth (Yule)
        (0.8, 0.2),  # Supercritical birth
        (0.5, 0.5),  # Critical (lam == mu)
        (0.3, 0.9),  # Supercritical extinction (mu > lam)
    ],
)
def test_phylogeny_all_birth_death_parameter_regimes(
    birth_rate: float,
    death_rate: float,
) -> None:
    cfg = TreeConfig(
        num_leaves=16,
        root_depth_ky=4.0,
        birth_rate=birth_rate,
        death_rate=death_rate,
        polytomy_probability=0.0,
        min_branch_length_ky=0.15,
    )
    phylo = simulate_phylogeny(cfg, SeedHierarchy(master_seed=777))
    assert len(phylo.leaf_ids) == 16
    assert phylo.max_out_degree() == 2
    for edge in phylo.edges:
        assert edge.duration_ky >= cfg.min_branch_length_ky - 1e-9
    for leaf_id in phylo.leaf_ids:
        assert math.isclose(phylo.node(leaf_id).time_from_root_ky, 4.0, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 2. Polytomies & Outgroups
# ---------------------------------------------------------------------------


def test_polytomy_zero_produces_strictly_bifurcating_trees() -> None:
    cfg = TreeConfig(
        num_leaves=12,
        root_depth_ky=4.0,
        polytomy_probability=0.0,
        min_branch_length_ky=0.15,
    )
    for seed in range(10):
        phylo = simulate_phylogeny(cfg, SeedHierarchy(master_seed=seed))
        assert phylo.polytomy_nodes() == ()
        assert phylo.max_out_degree() == 2
        assert len(phylo.internal_node_ids) == 11


def test_polytomy_probability_generates_bounded_hard_multifurcations() -> None:
    cfg = TreeConfig(
        num_leaves=24,
        root_depth_ky=4.0,
        polytomy_probability=0.35,
        max_polytomy_degree=5,
        min_branch_length_ky=0.15,
    )
    observed_polytomies = 0
    observed_max_degree = 2
    for seed in range(20):
        phylo = simulate_phylogeny(cfg, SeedHierarchy(master_seed=1000 + seed))
        assert len(phylo.leaf_ids) == 24
        max_deg = phylo.max_out_degree()
        assert max_deg <= cfg.max_polytomy_degree
        observed_max_degree = max(observed_max_degree, max_deg)
        observed_polytomies += len(phylo.polytomy_nodes())
        for edge in phylo.edges:
            assert edge.duration_ky >= cfg.min_branch_length_ky - 1e-9

    assert observed_polytomies > 0
    assert observed_max_degree >= 3


def test_outgroup_attachment_and_ingroup_crn_invariance() -> None:
    base_cfg = TreeConfig(
        num_leaves=10,
        root_depth_ky=4.0,
        polytomy_probability=0.10,
        include_outgroup=False,
    )
    out_cfg = base_cfg.model_copy(update={"include_outgroup": True})

    seed = SeedHierarchy(master_seed=4242)
    phylo_no_out = simulate_phylogeny(base_cfg, seed)
    phylo_with_out = simulate_phylogeny(out_cfg, seed)

    assert phylo_with_out.root_id == "N_SUPERROOT"
    assert phylo_with_out.ingroup_root_id == "N00"
    assert phylo_with_out.node("N_SUPERROOT").children_ids == ("N00", "OUT01")
    assert phylo_with_out.outgroup_leaf_ids == ("OUT01",)
    assert phylo_with_out.ingroup_leaf_ids == phylo_no_out.ingroup_leaf_ids
    assert len(phylo_with_out.leaf_ids) == 11
    assert phylo_with_out.node("OUT01").is_outgroup is True
    assert phylo_with_out.node("OUT01").is_leaf is True

    # Strictly ultrametric including OUT01, while N00->leaves remains exact root_depth_ky.
    offset = phylo_with_out.node("N00").time_from_root_ky
    assert offset >= base_cfg.min_branch_length_ky
    assert math.isclose(phylo_with_out.total_depth_ky, offset + base_cfg.root_depth_ky, abs_tol=1e-9)
    for lid in phylo_with_out.leaf_ids:
        assert math.isclose(
            phylo_with_out.node(lid).time_from_root_ky,
            phylo_with_out.total_depth_ky,
            abs_tol=1e-9,
        )

    # Every ingroup branch keeps exact same branch_id and duration_ky!
    for edge in phylo_no_out.edges:
        matched = phylo_with_out.edge(edge.branch_id)
        assert math.isclose(matched.duration_ky, edge.duration_ky, abs_tol=1e-9)
        assert matched.is_terminal == edge.is_terminal


# ---------------------------------------------------------------------------
# 3. Contemporaneous Active Branches & Newick Round-Trip
# ---------------------------------------------------------------------------


def test_active_branches_at_partitions_contemporaneous_lineages() -> None:
    cfg = TreeConfig(num_leaves=14, root_depth_ky=4.0, polytomy_probability=0.15)
    phylo = simulate_phylogeny(cfg, SeedHierarchy(master_seed=99))

    assert phylo.active_branches_at(-0.1) == ()
    assert phylo.active_branches_at(phylo.total_depth_ky + 0.1) == ()

    at_root = phylo.active_branches_at(0.0)
    assert len(at_root) == len(phylo.node(phylo.root_id).children_ids)

    at_present = phylo.active_branches_at(phylo.total_depth_ky)
    assert len(at_present) == len(phylo.leaf_ids)
    assert all(edge.is_terminal for edge in at_present)

    # Lineage count must be monotonically non-decreasing across calendar time,
    # with zero double-counting at speciation timestamps.
    check_times = sorted(
        {
            0.0,
            phylo.total_depth_ky,
            *[n.time_from_root_ky for n in phylo.nodes],
            *[float(t) for t in np.linspace(0.0, phylo.total_depth_ky, 41)],
        }
    )
    prev_count = 0
    for t_ky in check_times:
        active = phylo.active_branches_at(t_ky)
        assert len(active) >= prev_count
        # Every active branch must cover a disjoint set of descendant leaves, summing to all leaves.
        covered_leaves: list[str] = []
        for edge in active:
            covered_leaves.extend(phylo.descendant_leaves(edge.child_id))
        assert sorted(covered_leaves) == sorted(phylo.leaf_ids)
        prev_count = len(active)


@pytest.mark.parametrize("include_outgroup", [False, True])
@pytest.mark.parametrize("polytomy_probability", [0.0, 0.35])
def test_newick_round_trip_bare_prefixed_and_clock_scaled(
    include_outgroup: bool,
    polytomy_probability: float,
) -> None:
    tree_cfg = TreeConfig(
        num_leaves=10,
        root_depth_ky=4.0,
        polytomy_probability=polytomy_probability,
        include_outgroup=include_outgroup,
    )
    seed = SeedHierarchy(master_seed=31415)
    phylo = simulate_phylogeny(tree_cfg, seed)
    geo = simulate_geography(phylo, GeographyRateConfig(), seed)

    # 1. Bare calendar Newick round-trip.
    bare_nwk = phylo.to_newick()
    parsed_bare = newick.loads(bare_nwk)
    assert len(parsed_bare) == 1
    root_bare = parsed_bare[0]
    assert root_bare.name == phylo.root_id

    parsed_nodes_bare = {n.name: n for n in root_bare.walk()}
    assert set(parsed_nodes_bare) == {n.node_id for n in phylo.nodes}
    for edge in phylo.edges:
        parsed_child = parsed_nodes_bare[edge.child_id]
        assert parsed_child.length is not None
        assert math.isclose(parsed_child.length, edge.duration_ky, abs_tol=1e-5)

    # 2. Dataset-prefixed single-quoted Newick round-trip (cldf.py compatibility).
    prefix = "SYNTH_STD_001"
    prefixed_nwk = phylo.to_newick(dataset_prefix=prefix)
    assert f"'{prefix}:L01':" in prefixed_nwk
    assert f"'{prefix}:{phylo.root_id}'" in prefixed_nwk
    parsed_pref = newick.loads(prefixed_nwk)
    assert len(parsed_pref) == 1
    parsed_nodes_pref = {n.name.strip("'"): n for n in parsed_pref[0].walk()}
    expected_pref_names = {f"{prefix}:{n.node_id}" for n in phylo.nodes}
    assert set(parsed_nodes_pref) == expected_pref_names
    for edge in phylo.edges:
        parsed_child = parsed_nodes_pref[f"{prefix}:{edge.child_id}"]
        assert parsed_child.length is not None
        assert math.isclose(parsed_child.length, edge.duration_ky, abs_tol=1e-5)

    # 3. Effective evolutionary (phonological clock-scaled) Newick round-trip.
    phon_lengths = geo.effective_branch_lengths("phon")
    scaled_nwk = phylo.to_newick(dataset_prefix=prefix, branch_lengths=phon_lengths)
    parsed_scaled = newick.loads(scaled_nwk)[0]
    scaled_nodes = {n.name.strip("'"): n for n in parsed_scaled.walk()}
    for edge in phylo.edges:
        parsed_child = scaled_nodes[f"{prefix}:{edge.child_id}"]
        assert parsed_child.length is not None
        assert math.isclose(parsed_child.length, phon_lengths[edge.branch_id], abs_tol=1e-5)


# ---------------------------------------------------------------------------
# 4. CRN Invariance & Bounded 2D OU / Truth Sidecar Invariants
# ---------------------------------------------------------------------------


def test_crn_invariance_across_subsystems_and_borrowing_changes() -> None:
    tree_cfg = TreeConfig(num_leaves=12, root_depth_ky=4.0, polytomy_probability=0.10)
    geo_cfg = GeographyRateConfig(island_jump_probability=0.20, beta_iso=0.55)

    h1 = SeedHierarchy(master_seed=2026)
    p1 = simulate_phylogeny(tree_cfg, h1)
    g1 = simulate_geography(
        p1,
        geo_cfg,
        h1,
        borrowing_config=BorrowingConfig(enabled=True, spatial_decay_scale=2.5),
    )

    # Perturb unrelated subsystems heavily on a second hierarchy with identical master_seed.
    h2 = SeedHierarchy(master_seed=2026)
    _ = h2.generator("borrowing").random(5000)
    _ = h2.generator("noise").random(5000)
    _ = h2.generator("sound_change", branch_id="N00->L01").normal(size=1000)
    p2 = simulate_phylogeny(tree_cfg, h2)
    g2 = simulate_geography(
        p2,
        geo_cfg,
        h2,
        borrowing_config=BorrowingConfig(
            enabled=False,
            lognormal_mu=math.log(6.0),
            spatial_decay_scale=0.5,
        ),
    )

    assert p1 == p2
    assert g1.branches == g2.branches
    assert g1.to_geography_truth() == g2.to_geography_truth()

    # Spatial borrowing kernel does reflect the altered BorrowingConfig.spatial_decay_scale.
    mid_t = 0.5 * p1.total_depth_ky
    active = p1.active_branches_at(mid_t)
    mainland_active = [e for e in active if not g1.branch(e.branch_id).is_island_barrier]
    if len(mainland_active) >= 2:
        w1 = g1.contact_weight(mainland_active[0].branch_id, mainland_active[1].branch_id, mid_t)
        w2 = g2.contact_weight(mainland_active[0].branch_id, mainland_active[1].branch_id, mid_t)
        assert w1 != w2


def test_bounded_2d_ou_stays_inside_domain_radius_and_exports_truth_schema() -> None:
    tree_cfg = TreeConfig(num_leaves=12, root_depth_ky=5.0, include_outgroup=True)
    geo_cfg = GeographyRateConfig(
        domain_radius=6.0,
        ou_theta=0.25,
        ou_sigma=2.5,
        island_jump_probability=0.30,
        island_jump_distance=5.5,
    )
    seed = SeedHierarchy(master_seed=8080)
    phylo = simulate_phylogeny(tree_cfg, seed)
    geo = simulate_geography(phylo, geo_cfg, seed, dt_ky=0.04)

    assert isinstance(geo, SimulatedGeography)
    assert geo.dt_ky <= MAX_DT_KY

    for b in geo.branches:
        # Check step spacing <= dt_ky
        diffs = np.diff(np.asarray(b.time_grid_ky))
        assert np.all(diffs > 0.0)
        assert float(np.max(diffs)) <= geo.dt_ky + 1e-9

        # Check every trajectory point lies strictly within domain_radius
        for x, y in zip(b.x_trajectory, b.y_trajectory, strict=True):
            assert math.hypot(x, y) <= geo_cfg.domain_radius + 1e-9

        assert 0.0 <= b.mean_isolation_score <= 1.0
        assert b.r_phon > 0.0
        assert b.r_lex > 0.0

    truth_rows = geo.to_geography_truth()
    assert len(truth_rows) == len(phylo.nodes)
    assert all(isinstance(row, NodeGeographyTruth) for row in truth_rows)
    assert truth_rows[0].node_id == phylo.root_id
    assert truth_rows[0].x == 0.0 and truth_rows[0].y == 0.0
    assert truth_rows[0].branch_rate_multiplier == 1.0

    # Must validate inside ProtoLexiconTruthFile verbatim!
    truth_file = ProtoLexiconTruthFile(
        family_id="SYNTH_GEO_TEST",
        dataset_id="SYNTH_GEO_TEST",
        root_node_id=phylo.root_id,
        newick=phylo.to_newick(),
        node_geographies=truth_rows,
    )
    assert len(truth_file.node_geographies) == len(phylo.nodes)


# ---------------------------------------------------------------------------
# 5. Statistical Verification: Icelandic Effect, Contact Suppression, Correlation
# ---------------------------------------------------------------------------


def test_island_jumped_branches_have_lower_r_phon_positive_variance_and_near_zero_contact() -> None:
    tree_cfg = TreeConfig(num_leaves=14, root_depth_ky=4.0, polytomy_probability=0.05)
    geo_cfg = GeographyRateConfig(
        domain_radius=10.0,
        island_jump_probability=0.25,
        island_jump_distance=7.0,
        contact_bandwidth=2.5,
        beta_iso=0.85,
        sigma_clock=0.35,
        mean_preserving_rate_norm=True,
    )
    borrow_cfg = BorrowingConfig(spatial_decay_scale=2.5)

    island_r_phon: list[float] = []
    mainland_r_phon: list[float] = []
    island_r_lex: list[float] = []
    mainland_r_lex: list[float] = []
    island_max_contact: list[float] = []
    island_norm_contact: list[float] = []
    mainland_peer_contacts: list[float] = []
    resid_phon: list[float] = []
    resid_lex: list[float] = []

    for seed_idx in range(40):
        seed = SeedHierarchy(master_seed=5000 + seed_idx)
        phylo = simulate_phylogeny(tree_cfg, seed)
        geo = simulate_geography(phylo, geo_cfg, seed, borrowing_config=borrow_cfg)

        for b in geo.branches:
            loc = geo_cfg.mu_0 - geo_cfg.beta_iso * b.mean_isolation_score
            resid_phon.append((math.log(b.raw_r_phon) - loc) / geo_cfg.sigma_clock)
            resid_lex.append((math.log(b.raw_r_lex) - loc) / geo_cfg.sigma_clock)

            mid_t = 0.5 * (b.t_start_ky + b.t_end_ky)
            peer_weights = geo.donor_contact_weights(b.branch_id, mid_t)

            if b.island_jump:
                island_r_phon.append(b.r_phon)
                island_r_lex.append(b.r_lex)
                if peer_weights:
                    island_max_contact.append(max(peer_weights.values()))
                island_norm_contact.append(geo.normalized_contact_factor(b.branch_id, mid_t))
            elif not b.is_island_barrier:
                mainland_r_phon.append(b.r_phon)
                mainland_r_lex.append(b.r_lex)
                # Check peer contacts specifically with other mainland peers
                for donor_id, w in peer_weights.items():
                    if not geo.branch(donor_id).is_island_barrier:
                        mainland_peer_contacts.append(w)

    assert len(island_r_phon) >= 50
    assert len(mainland_r_phon) >= 200

    mean_isl_phon = float(np.mean(island_r_phon))
    mean_main_phon = float(np.mean(mainland_r_phon))
    std_isl_phon = float(np.std(island_r_phon, ddof=1))
    std_main_phon = float(np.std(mainland_r_phon, ddof=1))

    # 1. Island-jumped branches are significantly more conservative on average (Icelandic effect).
    se_diff = math.sqrt(
        (std_isl_phon ** 2) / len(island_r_phon) + (std_main_phon ** 2) / len(mainland_r_phon)
    )
    t_stat = (mean_main_phon - mean_isl_phon) / se_diff
    assert mean_isl_phon < mean_main_phon * 0.80
    assert float(np.mean(island_r_lex)) < float(np.mean(mainland_r_lex)) * 0.80
    assert t_stat > 8.0

    # 2. Positive variance & realistic stochastic overlap (not rigidly clamped).
    assert std_isl_phon > 0.10
    assert max(island_r_phon) > min(mainland_r_phon)

    # 3. Deterministic near-zero contact weight & normalized contact factor for island-jumped branches.
    assert max(island_max_contact) < 1e-4
    assert max(island_norm_contact) < 1e-4
    assert float(np.mean(mainland_peer_contacts)) > 0.25

    # 4. Correlated bivariate lognormal residuals match rho = 0.30.
    empirical_rho = float(np.corrcoef(resid_phon, resid_lex)[0, 1])
    assert abs(empirical_rho - 0.30) < 0.08


# ---------------------------------------------------------------------------
# 6. B10 Regression Test: Zero Rate Drift Between 6-Tip and 40-Tip Trees
# ---------------------------------------------------------------------------


def test_b10_scale_invariance_between_6_and_40_leaves() -> None:
    geo_norm_cfg = GeographyRateConfig(
        island_jump_probability=0.10,
        beta_iso=0.45,
        sigma_clock=0.35,
        mean_preserving_rate_norm=True,
    )
    geo_raw_cfg = geo_norm_cfg.model_copy(update={"mean_preserving_rate_norm": False})

    norm_means: dict[int, list[float]] = {6: [], 40: []}
    raw_means: dict[int, list[float]] = {6: [], 40: []}
    iso_means: dict[int, list[float]] = {6: [], 40: []}
    contact_medians: dict[int, list[float]] = {6: [], 40: []}

    for n_leaves in (6, 40):
        tree_cfg = TreeConfig(
            num_leaves=n_leaves,
            root_depth_ky=4.0,
            polytomy_probability=0.05,
            min_branch_length_ky=0.12,
        )
        for seed_idx in range(25):
            seed = SeedHierarchy(master_seed=9000 + seed_idx)
            phylo = simulate_phylogeny(tree_cfg, seed)
            geo_norm = simulate_geography(phylo, geo_norm_cfg, seed)
            geo_raw = simulate_geography(phylo, geo_raw_cfg, seed)

            mainland_norm = [b.r_phon for b in geo_norm.branches if not b.is_island_barrier]
            norm_means[n_leaves].append(
                float(np.mean(mainland_norm)) if mainland_norm else float(np.mean([b.r_phon for b in geo_norm.branches]))
            )
            raw_means[n_leaves].append(float(np.mean([b.r_phon for b in geo_raw.branches])))
            iso_means[n_leaves].append(
                float(np.mean([b.mean_isolation_score for b in geo_raw.branches]))
            )

            # Check median normalized_contact_factor across extant leaves at present.
            present_factors = [
                geo_norm.normalized_contact_factor(e.branch_id, phylo.total_depth_ky)
                for e in phylo.active_branches_at(phylo.total_depth_ky)
            ]
            contact_medians[n_leaves].append(float(np.median(present_factors)))

    # With mean_preserving_rate_norm=True: mean r_phon is ~1.0 for BOTH 6-leaf and 40-leaf trees.
    assert abs(float(np.mean(norm_means[6])) - 1.0) < 1e-6
    assert abs(float(np.mean(norm_means[40])) - 1.0) < 1e-6

    # Even WITHOUT tree normalization (raw shifted lognormal): zero tree-size drift!
    raw_6 = float(np.mean(raw_means[6]))
    raw_40 = float(np.mean(raw_means[40]))
    assert abs(raw_40 - raw_6) / raw_6 < 0.08

    # Mean isolation score and median contact modulation stay scale-invariant across 6 vs 40 tips.
    iso_6 = float(np.mean(iso_means[6]))
    iso_40 = float(np.mean(iso_means[40]))
    assert abs(iso_40 - iso_6) < 0.08
    assert abs(float(np.mean(contact_medians[6])) - 1.0) < 0.15
    assert abs(float(np.mean(contact_medians[40])) - 1.0) < 0.15


# ---------------------------------------------------------------------------
# 7. Smoke Test Across All 6 Built-In Presets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", list(PresetName))
def test_all_six_presets_tree_and_geography_smoke(preset: PresetName) -> None:
    sim_cfg = SimulationConfig.from_preset(preset)
    seed = SeedHierarchy(master_seed=sim_cfg.seed)
    phylo = simulate_phylogeny(sim_cfg.tree, seed)
    geo = simulate_geography(
        phylo,
        sim_cfg.geography_rate,
        seed,
        borrowing_config=sim_cfg.borrowing,
    )

    assert len(phylo.ingroup_leaf_ids) == sim_cfg.tree.num_leaves
    nwk = phylo.to_newick(dataset_prefix=sim_cfg.family_id)
    parsed = newick.loads(nwk)
    assert len(parsed) == 1
    assert len(list(parsed[0].walk())) == len(phylo.nodes)

    truth = geo.to_geography_truth()
    assert len(truth) == len(phylo.nodes)
    mainland_rates = [b.r_phon for b in geo.branches if not b.is_island_barrier]
    if mainland_rates:
        assert math.isclose(
            float(np.mean(mainland_rates)),
            math.exp(sim_cfg.geography_rate.mu_0),
            abs_tol=1e-6,
        )


# ---------------------------------------------------------------------------
# 8. Audit Remediation Regressions (Exact OU Step, Polytomy Retry)
# ---------------------------------------------------------------------------


def test_exact_ou_step_no_oscillation_under_large_ou_theta() -> None:
    from conlang_cognate_generation.tree.geography import _simulate_branch_ou_path
    from conlang_cognate_generation.tree.phylo import PhyloEdge

    # With ou_theta=50.0 and step_dt=0.05 (ou_theta * dt = 2.5 >= 1.0), Euler-Maruyama
    # would overshoot and flip sign (5.0 -> -7.5); exact OU decays monotonically toward anchor.
    edge = PhyloEdge(
        branch_id="N00->L01",
        parent_id="N00",
        child_id="L01",
        t_start_ky=0.0,
        t_end_ky=0.25,
        duration_ky=0.25,
        is_terminal=True,
    )
    geo_cfg = GeographyRateConfig(
        domain_radius=10.0,
        ou_theta=50.0,
        ou_sigma=1e-9,
        island_jump_probability=0.0,
        island_jump_distance=0.0,
    )
    rng = SeedHierarchy(master_seed=1234).generator("geography")
    _, xs, ys, did_jump, _, _ = _simulate_branch_ou_path(
        edge,
        parent_x=5.0,
        parent_y=-4.0,
        parent_anchor=(0.0, 0.0),
        parent_island_group=None,
        geo_config=geo_cfg,
        dt_ky=0.05,
        rng=rng,
    )
    assert did_jump is False
    # Exact decay factor exp(-50 * 0.05) = exp(-2.5) > 0: no sign reversal, strictly shrinking toward 0.
    assert np.all(xs > 0.0)
    assert np.all(ys < 0.0)
    assert np.all(np.diff(xs) < 0.0)
    assert np.all(np.diff(ys) > 0.0)
    assert math.isclose(float(xs[1]), 5.0 * math.exp(-2.5), rel_tol=1e-6)
    assert math.isclose(float(ys[1]), -4.0 * math.exp(-2.5), rel_tol=1e-6)

    # Full simulate_geography with tiny ou_theta (tests expm1 stability) and large ou_theta stays bounded and finite.
    tree_cfg = TreeConfig(num_leaves=8, root_depth_ky=3.0)
    for theta in (1e-6, 60.0):
        seed = SeedHierarchy(master_seed=404)
        phylo = simulate_phylogeny(tree_cfg, seed)
        geo = simulate_geography(
            phylo,
            GeographyRateConfig(domain_radius=8.0, ou_theta=theta, ou_sigma=1.2),
            seed,
        )
        for b in geo.branches:
            for x, y in zip(b.x_trajectory, b.y_trajectory, strict=True):
                assert math.isfinite(x) and math.isfinite(y)
                assert math.hypot(x, y) <= 8.0 + 1e-9


def test_polytomy_retry_preserves_min_branch_length_and_degree_cap() -> None:
    cfg = TreeConfig(
        num_leaves=16,
        root_depth_ky=4.0,
        polytomy_probability=0.25,
        max_polytomy_degree=3,
        min_branch_length_ky=0.15,
    )
    for seed in range(15):
        phylo = simulate_phylogeny(cfg, SeedHierarchy(master_seed=6000 + seed))
        assert phylo.max_out_degree() <= 3
        for edge in phylo.edges:
            assert edge.duration_ky >= cfg.min_branch_length_ky - 1e-9


# ---------------------------------------------------------------------------
# 9. v0.3 Bounded OU Prestige & Asymmetric Donor Contact Weights
# ---------------------------------------------------------------------------


def test_prestige_rng_isolation_preserves_xy_and_clock_rates_bit_for_bit() -> None:
    tree_cfg = TreeConfig(num_leaves=12, root_depth_ky=4.0, polytomy_probability=0.10)
    seed = SeedHierarchy(master_seed=202603)
    phylo = simulate_phylogeny(tree_cfg, seed)

    g_zero = simulate_geography(
        phylo,
        GeographyRateConfig(island_jump_probability=0.20, prestige_drift_sigma=0.0),
        seed,
    )
    g_mid = simulate_geography(
        phylo,
        GeographyRateConfig(island_jump_probability=0.20, prestige_drift_sigma=0.45),
        seed,
    )
    g_high = simulate_geography(
        phylo,
        GeographyRateConfig(island_jump_probability=0.20, prestige_drift_sigma=2.0),
        seed,
    )

    for b0, bm, bh in zip(g_zero.branches, g_mid.branches, g_high.branches, strict=True):
        assert b0.x_trajectory == bm.x_trajectory == bh.x_trajectory
        assert b0.y_trajectory == bm.y_trajectory == bh.y_trajectory
        assert b0.isolation_trajectory == bm.isolation_trajectory == bh.isolation_trajectory
        assert b0.mean_isolation_score == bm.mean_isolation_score == bh.mean_isolation_score
        assert b0.r_phon == bm.r_phon == bh.r_phon
        assert b0.r_lex == bm.r_lex == bh.r_lex
        assert b0.raw_r_phon == bm.raw_r_phon == bh.raw_r_phon
        assert b0.raw_r_lex == bm.raw_r_lex == bh.raw_r_lex
        assert b0.start_prestige == 0.0
        assert b0.end_prestige == 0.0
        assert b0.mean_prestige == 0.0

    assert any(abs(b.end_prestige) > 1e-6 for b in g_mid.branches)
    assert any(abs(b.end_prestige) > 1e-6 for b in g_high.branches)


def test_prestige_split_inheritance_bounds_and_queries() -> None:
    tree_cfg = TreeConfig(num_leaves=10, root_depth_ky=4.0, include_outgroup=True)
    geo_cfg = GeographyRateConfig(prestige_drift_sigma=3.5)
    seed = SeedHierarchy(master_seed=7171)
    phylo = simulate_phylogeny(tree_cfg, seed)
    geo = simulate_geography(phylo, geo_cfg, seed)

    by_child = {b.child_id: b for b in geo.branches}
    for b in geo.branches:
        if b.parent_id == phylo.root_id:
            assert b.start_prestige == 0.0
        else:
            parent_branch = by_child[b.parent_id]
            assert b.start_prestige == parent_branch.end_prestige

        assert len(b.prestige_trajectory) == len(b.time_grid_ky)
        assert b.prestige_trajectory[0] == b.start_prestige
        assert b.prestige_trajectory[-1] == b.end_prestige
        assert -2.5 <= b.mean_prestige <= 2.5
        for p in b.prestige_trajectory:
            assert -2.5 <= p <= 2.5

        mid_t = 0.5 * (b.t_start_ky + b.t_end_ky)
        p_mid = geo.prestige_at(b.branch_id, mid_t)
        assert -2.5 <= p_mid <= 2.5
        assert math.isclose(geo.prestige_at(b.branch_id, b.t_start_ky), b.start_prestige, abs_tol=1e-12)
        assert math.isclose(geo.prestige_at(b.branch_id, b.t_end_ky), b.end_prestige, abs_tol=1e-12)

    with pytest.raises(ValueError, match="cannot query prestige"):
        geo.prestige_at(geo.branches[0].branch_id, phylo.total_depth_ky + 1.0)


def test_donor_contact_weights_prestige_asymmetry_and_zero_symmetry() -> None:
    tree_cfg = TreeConfig(num_leaves=10, root_depth_ky=4.0, polytomy_probability=0.0)
    geo_cfg = GeographyRateConfig(island_jump_probability=0.0, prestige_drift_sigma=0.8)
    seed = SeedHierarchy(master_seed=9191)
    phylo = simulate_phylogeny(tree_cfg, seed)

    geo_sym = simulate_geography(
        phylo,
        geo_cfg,
        seed,
        borrowing_config=BorrowingConfig(prestige_asymmetry_strength=0.0, spatial_decay_scale=2.5),
    )
    alpha = 0.85
    geo_asym = simulate_geography(
        phylo,
        geo_cfg,
        seed,
        borrowing_config=BorrowingConfig(prestige_asymmetry_strength=alpha, spatial_decay_scale=2.5),
    )

    t_query = phylo.total_depth_ky
    active = phylo.active_branches_at(t_query)
    assert len(active) >= 2

    # Pick the highest-prestige and lowest-prestige extant lineages.
    sorted_by_p = sorted(active, key=lambda e: geo_asym.prestige_at(e.branch_id, t_query))
    low_b = sorted_by_p[0].branch_id
    high_b = sorted_by_p[-1].branch_id
    p_low = geo_asym.prestige_at(low_b, t_query)
    p_high = geo_asym.prestige_at(high_b, t_query)
    assert p_high > p_low + 0.1

    # Symmetry when prestige_asymmetry_strength == 0.0 (matches raw contact_weight identically).
    sym_for_low = geo_sym.donor_contact_weights(low_b, t_query)
    sym_for_high = geo_sym.donor_contact_weights(high_b, t_query)
    assert sym_for_low[high_b] == geo_sym.contact_weight(high_b, low_b, t_query)
    assert sym_for_high[low_b] == geo_sym.contact_weight(low_b, high_b, t_query)
    assert math.isclose(sym_for_low[high_b], sym_for_high[low_b], rel_tol=1e-12)

    # Asymmetry when alpha > 0: higher-prestige donor exerts strictly higher effective weight.
    asym_for_low = geo_asym.donor_contact_weights(low_b, t_query)
    asym_for_high = geo_asym.donor_contact_weights(high_b, t_query)
    w_spatial = geo_asym.contact_weight(high_b, low_b, t_query)
    clipped_diff = min(2.5, max(-2.5, p_high - p_low))
    assert math.isclose(asym_for_low[high_b], w_spatial * math.exp(alpha * clipped_diff), rel_tol=1e-12)
    assert math.isclose(asym_for_high[low_b], w_spatial * math.exp(-alpha * clipped_diff), rel_tol=1e-12)
    assert asym_for_low[high_b] > asym_for_high[low_b]


def test_node_geography_truth_exports_prestige_score_and_fixture_backcompat() -> None:
    tree_cfg = TreeConfig(num_leaves=8, root_depth_ky=3.5)
    geo_cfg = GeographyRateConfig(prestige_drift_sigma=0.6)
    seed = SeedHierarchy(master_seed=3030)
    phylo = simulate_phylogeny(tree_cfg, seed)
    geo = simulate_geography(phylo, geo_cfg, seed)

    truth_rows = geo.to_geography_truth()
    by_node = {row.node_id: row for row in truth_rows}
    assert by_node[phylo.root_id].prestige_score == 0.0
    for b in geo.branches:
        assert by_node[b.child_id].prestige_score == round(b.end_prestige, 4)

    # Manual BranchGeographyState fixture omitting prestige_trajectory must auto-populate cleanly.
    fixture = BranchGeographyState(
        branch_id="N00->L01",
        parent_id="N00",
        child_id="L01",
        t_start_ky=0.0,
        t_end_ky=1.0,
        duration_ky=1.0,
        start_x=0.0,
        start_y=0.0,
        end_x=0.5,
        end_y=-0.2,
        mean_isolation_score=0.4,
        r_phon=1.0,
        r_lex=1.0,
        raw_r_phon=1.0,
        raw_r_lex=1.0,
        effective_phon_length_ky=1.0,
        effective_lex_length_ky=1.0,
        time_grid_ky=(0.0, 0.5, 1.0),
        x_trajectory=(0.0, 0.25, 0.5),
        y_trajectory=(0.0, -0.1, -0.2),
        isolation_trajectory=(0.4, 0.4, 0.4),
        start_prestige=0.75,
    )
    assert fixture.prestige_trajectory == (0.75, 0.75, 0.75)

    with pytest.raises(ValueError, match="trajectories must share identical length"):
        BranchGeographyState(
            branch_id="N00->L01",
            parent_id="N00",
            child_id="L01",
            t_start_ky=0.0,
            t_end_ky=1.0,
            duration_ky=1.0,
            start_x=0.0,
            start_y=0.0,
            end_x=0.5,
            end_y=-0.2,
            mean_isolation_score=0.4,
            r_phon=1.0,
            r_lex=1.0,
            raw_r_phon=1.0,
            raw_r_lex=1.0,
            effective_phon_length_ky=1.0,
            effective_lex_length_ky=1.0,
            time_grid_ky=(0.0, 0.5, 1.0),
            x_trajectory=(0.0, 0.25, 0.5),
            y_trajectory=(0.0, -0.1, -0.2),
            isolation_trajectory=(0.4, 0.4, 0.4),
            prestige_trajectory=(0.1, 0.2),
        )

