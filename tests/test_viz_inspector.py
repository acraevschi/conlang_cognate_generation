"""Self-contained unit, integration, and CLI tests for SynthPhylo's interactive inspector (`viz` & `synthphylo inspect`)."""

from __future__ import annotations

import ast
import base64
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

from conlang_cognate_generation.cli import main as cli_main
from conlang_cognate_generation.engine import export_simulation_bundle, simulate_family
from conlang_cognate_generation.golden import write_golden_fixture
from conlang_cognate_generation.schemas import PresetName, SimulationConfig
from conlang_cognate_generation.viz import (
    INSPECTOR_SCHEMA_VERSION,
    TAILWIND_SCRIPT_URL,
    extract_family_view_payload,
    extract_multi_family_payload,
    parse_newick_tree,
    render_family_inspector_html,
    write_family_inspector,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VIZ_DIR = REPO_ROOT / "src" / "conlang_cognate_generation" / "viz"

_PLAIN_PAYLOAD_RE = re.compile(
    r'<script id="synthphylo-payload" type="application/json">(.*?)</script>',
    re.DOTALL,
)
_GZ_PAYLOAD_RE = re.compile(
    r'<script id="synthphylo-payload-gz" type="application/octet-stream">(.*?)</script>',
    re.DOTALL,
)


def _extract_embedded_html_payload(html_text: str) -> dict[str, Any]:
    """Parse either plain JSON or gzip+base64 embedded inspector payload from rendered HTML."""
    plain_match = _PLAIN_PAYLOAD_RE.search(html_text)
    if plain_match:
        return json.loads(plain_match.group(1))
    gz_match = _GZ_PAYLOAD_RE.search(html_text)
    if gz_match:
        compressed = base64.b64decode(gz_match.group(1).strip())
        decompressed = gzip.decompress(compressed).decode("utf-8")
        return json.loads(decompressed)
    raise AssertionError("HTML contains neither synthphylo-payload nor synthphylo-payload-gz script tag")


def _assert_antigravity_token_hygiene(html_text: str) -> None:
    """Verify CSS custom-property hygiene required for standalone and Antigravity UI embeds."""
    assert TAILWIND_SCRIPT_URL in html_text
    assert "tailwindcss.min.js" in html_text
    assert "themechange" in html_text
    assert ":root" not in html_text
    assert "--vscode-" not in html_text
    assert "--app-" not in html_text


@pytest.fixture(scope="module")
def golden_bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("golden_viz")
    res = write_golden_fixture(
        root,
        family_id="SYNTH_GOLDEN_001",
        emit_workbench_payload=True,
        export_paradigms=True,
    )
    return res.bundle_root


@pytest.fixture(scope="module")
def six_preset_bundles(tmp_path_factory: pytest.TempPathFactory, golden_bundle_dir: Path) -> list[tuple[str, Path]]:
    """Build 6 compact bundles across all SynthPhylo presets (golden_fixture + 5 simulated presets)."""
    root = tmp_path_factory.mktemp("six_presets")
    bundles: list[tuple[str, Path]] = [("golden_fixture", golden_bundle_dir)]
    sim_presets = (
        PresetName.STANDARD.value,
        PresetName.ICELANDIC_ISOLATE.value,
        PresetName.TONAL_SINOSPHERE.value,
        PresetName.FUSIONAL_PARADIGMATIC.value,
        PresetName.HIGH_CONTACT_SPRACHBUND.value,
    )
    for idx, preset_name in enumerate(sim_presets):
        base = SimulationConfig.from_preset(preset_name)
        cfg = base.model_copy(
            update={
                "family_id": f"FAM_{preset_name.upper()}",
                "seed": 500 + idx,
                "tree": base.tree.model_copy(update={"num_leaves": 4}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 10}),
                "emit_workbench_payload": False,
            }
        )
        bundle = simulate_family(cfg)
        exported = export_simulation_bundle(
            bundle,
            root,
            emit_workbench_payload=False,
            export_paradigms=cfg.morphology.export_paradigms,
            export_schemas=False,
        )
        bundles.append((preset_name, exported.bundle_root))
    return bundles


# ---------------------------------------------------------------------------
# 1. Pure-Python Newick Parser
# ---------------------------------------------------------------------------


def test_parse_newick_tree_binary_exact_layout() -> None:
    newick = "((L01:1.5,L02:1.5)N01:1.0,(L03:1.5,L04:1.5)N02:1.0)N00;"
    parsed = parse_newick_tree(newick)

    assert parsed["root_id"] == "N00"
    assert parsed["root_depth_ky"] == pytest.approx(2.5)

    nodes = {n["id"]: n for n in parsed["nodes"]}
    assert set(nodes) == {"N00", "N01", "N02", "L01", "L02", "L03", "L04"}

    assert nodes["N00"]["is_root"] is True
    assert nodes["N00"]["is_leaf"] is False
    assert nodes["N00"]["t_start_ky"] == pytest.approx(0.0)
    assert nodes["N00"]["t_end_ky"] == pytest.approx(0.0)
    assert nodes["N00"]["y_order"] == pytest.approx(1.5)

    assert nodes["N01"]["t_start_ky"] == pytest.approx(0.0)
    assert nodes["N01"]["t_end_ky"] == pytest.approx(1.0)
    assert nodes["N01"]["y_order"] == pytest.approx(0.5)

    assert nodes["N02"]["t_start_ky"] == pytest.approx(0.0)
    assert nodes["N02"]["t_end_ky"] == pytest.approx(1.0)
    assert nodes["N02"]["y_order"] == pytest.approx(2.5)

    for leaf_id, expected_y in (("L01", 0.0), ("L02", 1.0), ("L03", 2.0), ("L04", 3.0)):
        assert nodes[leaf_id]["is_leaf"] is True
        assert nodes[leaf_id]["t_start_ky"] == pytest.approx(1.0)
        assert nodes[leaf_id]["t_end_ky"] == pytest.approx(2.5)
        assert nodes[leaf_id]["y_order"] == pytest.approx(expected_y)

    branches = {b["id"]: b for b in parsed["branches"]}
    assert set(branches) == {
        "N00->N01",
        "N01->L01",
        "N01->L02",
        "N00->N02",
        "N02->L03",
        "N02->L04",
    }
    assert branches["N00->N01"]["is_terminal"] is False
    assert branches["N01->L01"]["is_terminal"] is True
    assert branches["N01->L01"]["t_start_ky"] == pytest.approx(1.0)
    assert branches["N01->L01"]["t_end_ky"] == pytest.approx(2.5)


def test_parse_newick_tree_polytomy_layout() -> None:
    parsed = parse_newick_tree("(L01:1.0,L02:1.0,L03:1.0)N00;")
    assert parsed["root_id"] == "N00"
    assert parsed["root_depth_ky"] == pytest.approx(1.0)
    assert len(parsed["branches"]) == 3
    assert {b["id"] for b in parsed["branches"]} == {"N00->L01", "N00->L02", "N00->L03"}

    nodes = {n["id"]: n for n in parsed["nodes"]}
    assert nodes["N00"]["y_order"] == pytest.approx(1.0)
    assert nodes["L01"]["y_order"] == pytest.approx(0.0)
    assert nodes["L02"]["y_order"] == pytest.approx(1.0)
    assert nodes["L03"]["y_order"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    "bad_newick",
    [
        "",
        "   ",
        ";",
        "();",
        "(,);",
        "(L01:1.0,);",
        "(L01:1.0,L02:1.0",
        "(L01:1.0,L02:)",
        "(L01:1.0,L02:1.0)N00)EXTRA;",
        "L01:1.0,L02:1.0;",
        "(L01:inf,L02:1.0)N00;",
        "(L01:nan,L02:1.0)N00;",
        "(L01:-inf,L02:1.0)N00;",
        "('unterminated:1.0,L02:1.0)N00;",
        "(L01:1.0;L02:1.0)N00;",
    ],
)
def test_parse_newick_tree_rejects_empty_or_malformed(bad_newick: str) -> None:
    with pytest.raises(ValueError):
        parse_newick_tree(bad_newick)


def test_parse_newick_tree_quoted_labels_and_escaped_quotes() -> None:
    parsed = parse_newick_tree("('A''B':1.0,',':1.5,')':2.0)'R:0';")
    assert parsed["root_id"] == "R:0"
    assert parsed["root_depth_ky"] == pytest.approx(2.0)
    node_ids = {n["id"] for n in parsed["nodes"]}
    assert node_ids == {"R:0", "A'B", ",", ")"}
    assert {b["id"] for b in parsed["branches"]} == {"R:0->A'B", "R:0->,", "R:0->)"}


# ---------------------------------------------------------------------------
# 2. extract_family_view_payload on SYNTH_GOLDEN_001
# ---------------------------------------------------------------------------


def test_extract_family_view_payload_golden_fixture(golden_bundle_dir: Path) -> None:
    payload = extract_family_view_payload(golden_bundle_dir)

    # Top-level metadata & summary KPIs
    assert payload["schema_version"] == INSPECTOR_SCHEMA_VERSION
    assert payload["family_id"] == "SYNTH_GOLDEN_001"
    assert payload["preset"] == "golden_fixture"
    assert isinstance(payload["seed"], int)

    summary = payload["summary"]
    assert summary["num_leaves"] == 4
    assert summary["num_internal_nodes"] == 3
    assert summary["num_concepts"] == 18
    assert summary["num_forms"] == 72
    assert summary["is_tonal"] is True
    assert summary["has_paradigms"] is True
    assert 0.0 < summary["validated_target_rate"] < 1.0
    assert summary["loan_count"] >= 2

    # Tree enrichment (geo, inventory, tones, branch rule_count & rate_mult)
    nodes = {n["id"]: n for n in payload["tree"]["nodes"]}
    for nid, node in nodes.items():
        assert "geo" in node
        assert {"x", "y", "isolation", "rate_mult", "island_jump"} <= set(node["geo"])
        assert len(node["inventory"]) > 0, f"Expected non-empty inventory for {nid}"
    assert nodes["L01"]["tones"]
    assert nodes["L02"]["tones"]

    branches = {b["id"]: b for b in payload["tree"]["branches"]}
    assert branches["N00->N01"]["rule_count"] >= 1
    assert "rate_mult" in branches["N00->N01"]

    # Branch rules & phoneme classes
    n00_n01_rules = payload["branch_rules"]["N00->N01"]
    pal_rules = [r for r in n00_n01_rules if r["family"] == "palatalization"]
    assert pal_rules, "Expected palatalization rule on N00->N01"
    assert "$FRONT_VOWEL" in pal_rules[0]["dsl"]
    assert "FRONT_VOWEL" in pal_rules[0]["classes"]

    class_ids = {c["class_id"] for c in payload["phoneme_classes"]}
    assert {"FRONT_VOWEL", "VOWEL"} <= class_ids

    # Loans
    assert len(payload["loans"]) == 2

    # Forms & morpheme slices: CONCEPT_009 (*ka+pata -> kabada) & CONCEPT_004 (pa⁵⁵)
    c9_forms = payload["forms"]["CONCEPT_009"]
    assert c9_forms["N00"][0]["form"] == "kapata"
    assert c9_forms["N00"][0]["tokens"] == ["k", "a", "+", "p", "a", "t", "a"]
    assert [sl["role"] for sl in c9_forms["N00"][0]["slices"]] == ["compound_stem", "root"]

    assert c9_forms["N02"][0]["form"] == "kabada"
    assert [sl["role"] for sl in c9_forms["N02"][0]["slices"]] == ["compound_stem", "root"]
    assert c9_forms["L03"][0]["form"] == "kabada"
    assert [sl["role"] for sl in c9_forms["L03"][0]["slices"]] == ["compound_stem", "root"]

    c4_forms = payload["forms"]["CONCEPT_004"]
    assert c4_forms["L01"][0]["form"] == "pa⁵⁵"
    assert "⁵⁵" in c4_forms["L01"][0]["tokens"]

    # Derivation steps across all expected EdgeTag categories
    all_tags = {
        step["tag"]
        for steps in payload["derivation_steps"].values()
        for step in steps
    }
    assert {"SUB", "FUSION", "TRANSPHON", "ANALOGY", "CITATION_SHIFT", "LOAN", "NOISE"} <= all_tags

    # Paradigms: CONCEPT_010 (*rad / *rad-a 4 cells) & ANALOGY / CITATION_SHIFT badges
    p_by_c = payload["paradigms"]["by_concept"]
    assert "CONCEPT_010" in p_by_c
    c10 = p_by_c["CONCEPT_010"]
    assert len(c10["cells_order"]) == 4
    n00_cells = c10["by_node"]["N00"]["cells"]
    assert n00_cells["nom_sg"]["form"] == "rad"
    assert n00_cells["gen_sg"]["form"] == "rada"
    assert n00_cells["gen_sg"]["tokens"] == ["r", "a", "d", "-", "a"]

    c11_badges = {b for node_data in p_by_c["CONCEPT_011"]["by_node"].values() for b in node_data["badges"]}
    c12_badges = {b for node_data in p_by_c["CONCEPT_012"]["by_node"].values() for b in node_data["badges"]}
    assert "ANALOGY" in c11_badges
    assert "CITATION_SHIFT" in c12_badges

    # Oracle: 3 regimes x 3 views, tie_alternatives, pcomp, and tone-view divergence
    oracle = payload["oracle"]
    assert len(oracle["regimes"]) == 3
    assert len(oracle["views"]) == 3
    rv_pairs = {(s["regime"], s["view"]) for s in oracle["summaries"]}
    assert len(rv_pairs) == 9

    rec_17_n00 = oracle["records"]["N00|CONCEPT_017"]
    primary_17 = rec_17_n00["rv"]["blind_observed__with_outgroups|raw_tokens"]
    assert primary_17["v"] == "underdetermined"
    assert primary_17["ta"]

    rec_10_n00 = oracle["records"]["N00|CONCEPT_010"]
    assert rec_10_n00["pcomp"] is not None
    assert rec_10_n00["pcomp"]["resolves"] is True

    rec_04_n01 = oracle["records"]["N01|CONCEPT_004"]
    assert rec_04_n01["rv"]["blind_observed__subtree_only|raw_tokens"]["v"] == "validated_target"
    assert rec_04_n01["rv"]["blind_observed__subtree_only|segmental_only"]["v"] == "underdetermined"

    # Full JSON round-trip
    round_tripped = json.loads(json.dumps(payload, ensure_ascii=False))
    assert round_tripped == payload


def test_extract_family_view_payload_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_family_view_payload(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty_bundle"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        extract_family_view_payload(empty_dir)


# ---------------------------------------------------------------------------
# 3. extract_multi_family_payload across 6 presets
# ---------------------------------------------------------------------------


def test_extract_multi_family_payload_six_presets(six_preset_bundles: list[tuple[str, Path]]) -> None:
    bundle_dirs = [path for _, path in six_preset_bundles]
    multi = extract_multi_family_payload(bundle_dirs)

    assert multi["schema_version"] == INSPECTOR_SCHEMA_VERSION
    families = multi["families"]
    assert len(families) == 6

    family_ids = [f["family_id"] for f in families]
    assert len(set(family_ids)) == 6

    by_preset = {f["preset"]: f for f in families}
    assert set(by_preset) == {
        "golden_fixture",
        "standard",
        "icelandic_isolate",
        "tonal_sinosphere",
        "fusional_paradigmatic",
        "high_contact_sprachbund",
    }
    assert by_preset["tonal_sinosphere"]["summary"]["morphology_profile"] == "isolating"
    assert by_preset["icelandic_isolate"]["summary"]["morphology_profile"] == "fusional"
    assert by_preset["fusional_paradigmatic"]["summary"]["morphology_profile"] == "fusional"


def test_extract_multi_family_payload_duplicate_ids_and_empty(golden_bundle_dir: Path) -> None:
    dup_payload = extract_multi_family_payload([golden_bundle_dir, golden_bundle_dir, golden_bundle_dir])
    assert [f["family_id"] for f in dup_payload["families"]] == [
        "SYNTH_GOLDEN_001",
        "SYNTH_GOLDEN_001_2",
        "SYNTH_GOLDEN_001_3",
    ]

    with pytest.raises(ValueError):
        extract_multi_family_payload([])


# ---------------------------------------------------------------------------
# 4. render_family_inspector_html & write_family_inspector
# ---------------------------------------------------------------------------


def test_render_family_inspector_html_standalone_and_antigravity_modes(
    six_preset_bundles: list[tuple[str, Path]],
    tmp_path: Path,
) -> None:
    bundle_dirs = [path for _, path in six_preset_bundles]
    multi_payload = extract_multi_family_payload(bundle_dirs)
    expected_ids = [f["family_id"] for f in multi_payload["families"]]

    # Standalone mode (antigravity_ui=False)
    standalone_html = render_family_inspector_html(multi_payload, antigravity_ui=False)
    _assert_antigravity_token_hygiene(standalone_html)
    assert "applyStandaloneThemeFallback" in standalone_html
    standalone_embedded = _extract_embedded_html_payload(standalone_html)
    assert [f["family_id"] for f in standalone_embedded["families"]] == expected_ids

    # Antigravity UI mode (antigravity_ui=True)
    ag_html = render_family_inspector_html(multi_payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(ag_html)
    assert "applyStandaloneThemeFallback" not in ag_html
    ag_embedded = _extract_embedded_html_payload(ag_html)
    assert [f["family_id"] for f in ag_embedded["families"]] == expected_ids
    assert len(ag_html.encode("utf-8")) < 1_200_000

    # Large payload (>450 KB) triggers gzip+base64 embedding and round-trips cleanly
    large_payload = {
        "schema_version": INSPECTOR_SCHEMA_VERSION,
        "families": [
            {**multi_payload["families"][0], "family_id": f"BIG_{i}"}
            for i in range(12)
        ],
    }
    large_html = render_family_inspector_html(large_payload, antigravity_ui=True)
    assert 'id="synthphylo-payload-gz"' in large_html
    assert [f["family_id"] for f in _extract_embedded_html_payload(large_html)["families"]] == [
        f"BIG_{i}" for i in range(12)
    ]

    # Single-family payload auto-wraps into families list
    single_family = multi_payload["families"][0]
    single_html = render_family_inspector_html(single_family, antigravity_ui=True)
    single_embedded = _extract_embedded_html_payload(single_html)
    assert len(single_embedded["families"]) == 1
    assert single_embedded["families"][0]["family_id"] == single_family["family_id"]

    # Invalid payloads raise ValueError
    with pytest.raises(ValueError):
        render_family_inspector_html({})
    with pytest.raises(ValueError):
        render_family_inspector_html({"families": []})

    # write_family_inspector writes both HTML and valid JSON
    out_html = tmp_path / "inspector" / "family.html"
    out_json = tmp_path / "inspector" / "family.json"
    written_path = write_family_inspector(
        bundle_dirs[:2],
        out_html,
        title="Two Families Test",
        antigravity_ui=True,
        export_json_path=out_json,
    )
    assert written_path == out_html
    assert out_html.is_file()
    assert out_json.is_file()
    written_html = out_html.read_text(encoding="utf-8")
    assert "Two Families Test" in written_html
    _assert_antigravity_token_hygiene(written_html)
    written_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(written_json["families"]) == 2


# ---------------------------------------------------------------------------
# 5. CLI `synthphylo inspect`
# ---------------------------------------------------------------------------


def test_cli_inspect_success_and_missing_bundle(
    six_preset_bundles: list[tuple[str, Path]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle1 = six_preset_bundles[0][1]
    bundle2 = six_preset_bundles[1][1]
    out_html = tmp_path / "cli_out" / "inspector.html"
    out_json = tmp_path / "cli_out" / "inspector.json"

    rc = cli_main(
        [
            "inspect",
            str(bundle1),
            str(bundle2),
            "--output",
            str(out_html),
            "--export-json",
            str(out_json),
            "--antigravity-ui",
            "--title",
            "Custom Title",
            "--json",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    cli_summary = json.loads(captured.out)
    assert cli_summary["command"] == "inspect"
    assert cli_summary["num_families"] == 2
    assert cli_summary["antigravity_ui"] is True
    assert cli_summary["output_html"] == str(out_html)
    assert cli_summary["export_json"] == str(out_json)

    html_text = out_html.read_text(encoding="utf-8")
    assert "Custom Title" in html_text
    assert "applyStandaloneThemeFallback" not in html_text
    _assert_antigravity_token_hygiene(html_text)

    exported = json.loads(out_json.read_text(encoding="utf-8"))
    assert [f["family_id"] for f in exported["families"]] == cli_summary["families"]

    # Missing bundle directory -> exit code 1
    bad_rc = cli_main(
        [
            "inspect",
            str(tmp_path / "nonexistent_bundle"),
            "--output",
            str(tmp_path / "bad.html"),
        ]
    )
    assert bad_rc == 1


# ---------------------------------------------------------------------------
# 6. Zero Forbidden Runtime Imports in conlang_cognate_generation.viz
# ---------------------------------------------------------------------------


def test_viz_has_zero_forbidden_runtime_imports() -> None:
    forbidden = {"matplotlib", "PIL", "lingpy", "scipy", "cognate_reconstruction"}
    py_files = sorted(VIZ_DIR.glob("*.py"))
    assert py_files, f"No Python files found in {VIZ_DIR}"

    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in forbidden, f"{py_path.name} imports forbidden module {alias.name!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in forbidden, f"{py_path.name} imports from forbidden module {node.module!r}"

    # Verify in a clean subprocess that importing conlang_cognate_generation.viz does not load any forbidden module
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys, conlang_cognate_generation.viz; "
                "forbidden = {'matplotlib', 'PIL', 'lingpy', 'scipy', 'cognate_reconstruction'}; "
                "loaded = sorted(m for m in sys.modules if m.split('.', 1)[0] in forbidden); "
                "print(json.dumps(loaded))"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(probe.stdout) == []


# ---------------------------------------------------------------------------
# 7. Audit Regression Tests (Blind Fallback, Outgroup, Escaping, XSS)
# ---------------------------------------------------------------------------


def test_blind_only_bundle_fallback_paradigms_and_tones(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """Stripping truth/ and identifiability_oracle.json still extracts paradigms and tonal node counts."""
    import shutil

    blind_dir = tmp_path / "blind_golden"
    shutil.copytree(golden_bundle_dir, blind_dir)
    shutil.rmtree(blind_dir / "truth")
    (blind_dir / "identifiability_oracle.json").unlink()

    payload = extract_family_view_payload(blind_dir)
    summary = payload["summary"]
    assert summary["has_paradigms"] is True
    assert summary["is_tonal"] is True
    assert summary["tonal_node_count"] >= 2
    assert summary["validated_target_rate"] is None

    # Paradigms populated directly from cldf/paradigms.csv
    par = payload["paradigms"]
    assert "CONCEPT_010" in par["concepts"]
    c10 = par["by_concept"]["CONCEPT_010"]
    assert len(c10["cells_order"]) == 4
    assert "L01" in c10["by_node"]
    assert c10["by_node"]["L01"]["cells"]["nom_sg"]["form"] == "rat⁴⁴"
    assert c10["by_node"]["L01"]["cells"]["gen_sg"]["form"] == "ra³³da"
    gen_roles = [sl["role"] for sl in c10["by_node"]["L01"]["cells"]["gen_sg"]["slices"]]
    assert gen_roles == ["root", "suffix"]

    # Renders cleanly with blind-only oracle empty-state message
    html_text = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)
    assert "No Identifiability Oracle data recorded" in html_text
    assert _extract_embedded_html_payload(html_text)["families"][0]["summary"]["tonal_node_count"] >= 2


def test_outgroup_superroot_extraction_and_rendering(tmp_path: Path) -> None:
    """Outgroup trees with long root label N_SUPERROOT extract and render with dynamic padL."""
    base = SimulationConfig.from_preset(PresetName.STANDARD.value)
    cfg = base.model_copy(
        update={
            "family_id": "FAM_OUTGROUP",
            "seed": 42,
            "tree": base.tree.model_copy(update={"num_leaves": 4, "include_outgroup": True}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 8}),
            "emit_workbench_payload": False,
        }
    )
    bundle = simulate_family(cfg)
    exported = export_simulation_bundle(
        bundle,
        tmp_path,
        emit_workbench_payload=False,
        export_paradigms=False,
        export_schemas=False,
    )

    payload = extract_family_view_payload(exported.bundle_root)
    assert payload["tree"]["root_id"] == "N_SUPERROOT"
    html_text = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)
    assert "rootNodeLabel.length * 7.5 + 18" in html_text
    assert _extract_embedded_html_payload(html_text)["families"][0]["tree"]["root_id"] == "N_SUPERROOT"


def test_embedded_payload_script_breakout_escaping_and_xss_guards(golden_bundle_dir: Path) -> None:
    """Verify <!-- <script></script> & > escaping in inline JSON and esc() guards in renderer JS."""
    payload = extract_family_view_payload(golden_bundle_dir)
    evil = "<!-- <script>alert('xss')</script> & >"
    payload["concepts"][0]["name"] = evil
    payload["concepts"][0]["debug_gloss"] = evil

    html_text = render_family_inspector_html(payload, antigravity_ui=True)
    plain_match = _PLAIN_PAYLOAD_RE.search(html_text)
    assert plain_match is not None, "Expected inline plain JSON script tag for single golden payload"
    raw_tag_body = plain_match.group(1)

    # Raw HTML-significant characters must never appear unescaped inside <script type="application/json">
    assert "<" not in raw_tag_body
    assert ">" not in raw_tag_body
    assert "&" not in raw_tag_body
    assert "<!--" not in raw_tag_body
    assert "</script>" not in raw_tag_body.lower()

    # Valid JSON round-trips the exact adversarial string verbatim
    round_tripped = _extract_embedded_html_payload(html_text)
    assert round_tripped["families"][0]["concepts"][0]["name"] == evil

    # Renderer JS escapes all numeric-assumed fields and validates Load JSON payloads
    for expected_guard in (
        "esc(r.step_order)",
        "esc(r.affected)",
        "esc(b.rule_count)",
        "esc(pc.cit_fs)",
        "esc(pc.par_fs)",
        "esc(cell.fs)",
        "esc(sl[0])",
        "esc(sl[2])",
        "esc(selRec.pcomp.cit_fs)",
        "esc(selRec.pcomp.par_fs)",
        "esc(selCell.fs)",
        "esc(String(selCell.v || 'unknown').toUpperCase())",
        "esc(l0.comp)",
        "esc(cnt)",
        "Array.isArray(f.tree.nodes)",
        "sp-clado-wrap",
        "sp-geo-wrap",
        "sp-mobile-filters-btn",
        "No concepts match current filter",
    ):
        assert expected_guard in html_text, f"Missing expected renderer guard: {expected_guard}"


# ---------------------------------------------------------------------------
# 8. Stage 1B Overhaul Tests (Backend P0 Fixes + 32-Inch Frontend & JSC Safety)
# ---------------------------------------------------------------------------


def test_derivation_trace_target_first_compound_no_foreign_leak(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """COMPOUND edges where src_cid != dst_cid attach ONLY to dst_cid (never polluting donor src_cid)."""
    import shutil

    bdir = tmp_path / "compound_leak_test"
    shutil.copytree(golden_bundle_dir, bdir)

    traces_path = bdir / "truth" / "derivation_traces.json"
    traces = json.loads(traces_path.read_text(encoding="utf-8"))
    # Mutated dst form IDs not present in final exported form_to_concept map:
    # 1) CONCEPT_001 donates stem to CONCEPT_002's compound
    # 2) CONCEPT_001 donates stem to a latent POOL_0026 compound (non-core concept)
    traces["edges"].extend(
        [
            {
                "edge_id": "EDGE_CMPD_CORE_L",
                "branch_id": "N00->N02",
                "event_id": "EVT_CMPD_TEST_1",
                "tag": "COMPOUND",
                "source_form_id": "F_N02_CONCEPT_001_nom_sg",
                "target_form_id": "F_N02_CONCEPT_002_cmpd3_nom_sg",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "compound_left:CONCEPT_001:ETY_ROOT_001",
            },
            {
                "edge_id": "EDGE_CMPD_CORE_R",
                "branch_id": "N00->N02",
                "event_id": "EVT_CMPD_TEST_1",
                "tag": "COMPOUND",
                "source_form_id": "F_N02_CONCEPT_003_nom_sg",
                "target_form_id": "F_N02_CONCEPT_002_cmpd3_nom_sg",
                "source_slot_ids": ["S3"],
                "target_slot_ids": ["S4"],
                "note": "compound_right:CONCEPT_003:ETY_ROOT_003",
            },
            {
                "edge_id": "EDGE_CMPD_POOL",
                "branch_id": "N00->N02",
                "event_id": "EVT_CMPD_TEST_2",
                "tag": "COMPOUND",
                "source_form_id": "F_N02_CONCEPT_001_nom_sg",
                "target_form_id": "F_N02_POOL_0026_cmpd4_nom_sg",
                "source_slot_ids": ["S5"],
                "target_slot_ids": ["S6"],
                "note": "compound_left:CONCEPT_001:ETY_ROOT_001",
            },
        ]
    )
    traces_path.write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")

    payload = extract_family_view_payload(bdir)
    c1_cmpd = [s for s in payload["derivation_steps"]["CONCEPT_001"] if s["tag"] == "COMPOUND"]
    c2_cmpd = [s for s in payload["derivation_steps"]["CONCEPT_002"] if s["tag"] == "COMPOUND"]
    assert c1_cmpd == [], f"Donor concept CONCEPT_001 should have zero COMPOUND leaks, got {c1_cmpd}"
    assert len(c2_cmpd) == 1
    assert "CONCEPT_001" in c2_cmpd[0]["summary"]
    assert "CONCEPT_003" in c2_cmpd[0]["summary"]

    c1_meta = next(c for c in payload["concepts"] if c["id"] == "CONCEPT_001")
    assert c1_meta.get("donated_to_compounds") == ["CONCEPT_002"]


def test_derivation_trace_mutated_citation_collapse_and_event_synthesis(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify multi-cell AFFIX collapse, mutated citation SUB/INS retention, and synthesized tonal/tone_loss steps."""
    import shutil

    bdir = tmp_path / "trace_fixes_test"
    shutil.copytree(golden_bundle_dir, bdir)

    traces_path = bdir / "truth" / "derivation_traces.json"
    traces = json.loads(traces_path.read_text(encoding="utf-8"))
    # 4 paradigm cells sharing one AFFIX event on CONCEPT_010 + mid-branch mutated citation SUB/INS + oblique-only SUB
    traces["edges"].extend(
        [
            {
                "edge_id": f"EDGE_AFF_{cell}",
                "branch_id": "N00->N02",
                "event_id": "EVT_AFF_TEST_01",
                "tag": "AFFIX",
                "source_form_id": f"F_N02_CONCEPT_010_{cell}",
                "target_form_id": f"F_N02_CONCEPT_010_{cell}_aff4",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2", "S3"],
                "note": f"clade_suffix:en:added=S_F_N02_CONCEPT_010_{cell}_aff4_aff_0,S_F_N02_CONCEPT_010_{cell}_aff4_aff_1",
            }
            for cell in ("nom_sg", "acc_sg", "gen_sg", "loc_sg")
        ]
        + [
            {
                "edge_id": "EDGE_MUT_SUB_CIT",
                "branch_id": "N00->N02",
                "event_id": "EVT_MUT_SUB_01",
                "tag": "SUB",
                "source_form_id": "F_N02_CONCEPT_010_nom_sg_aff4",
                "target_form_id": "F_N02_CONCEPT_010_nom_sg_aff4",
                "source_slot_ids": ["S2"],
                "target_slot_ids": ["S2"],
                "note": "R_N00_to_N02_0099_push:e>ə",
            },
            {
                "edge_id": "EDGE_MUT_INS_CIT",
                "branch_id": "N00->N02",
                "event_id": "EVT_MUT_INS_01",
                "tag": "INS",
                "source_form_id": "F_N02_CONCEPT_010_nom_sg_aff4",
                "target_form_id": "F_N02_CONCEPT_010_nom_sg_aff4",
                "source_slot_ids": [],
                "target_slot_ids": ["S_INS"],
                "note": "Ø > j after a",
            },
            {
                "edge_id": "EDGE_OBL_ONLY_SUB",
                "branch_id": "N00->N02",
                "event_id": "EVT_OBL_ONLY_01",
                "tag": "SUB",
                "source_form_id": "F_N02_CONCEPT_010_acc_sg_aff4",
                "target_form_id": "F_N02_CONCEPT_010_acc_sg_aff4",
                "source_slot_ids": ["S_OBL"],
                "target_slot_ids": ["S_OBL"],
                "note": "a > o",
            },
        ]
    )
    traces_path.write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")

    # Inject event-level tonogenesis, tone_drift, and tone_loss lacking trace edges
    events_path = bdir / "truth" / "events.json"
    events = json.loads(events_path.read_text(encoding="utf-8"))
    events["events"].extend(
        [
            {
                "event_id": "EVT_AFF_TEST_01",
                "branch_id": "N00->N02",
                "step_order": 2,
                "time_from_root_ky": 0.4,
                "event_kind": "morphology",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_N02_CONCEPT_010_nom_sg_aff4"],
                "details": {"operation": "clade_suffix"},
            },
            {
                "event_id": "EVT_TONO_SYNTH_01",
                "branch_id": "N00->N02",
                "step_order": 3,
                "time_from_root_ky": 0.55,
                "event_kind": "tonogenesis",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_N02_CONCEPT_010_nom_sg_aff4"],
                "details": {"mechanism": "onset_registrogenesis"},
            },
            {
                "event_id": "EVT_TDRIFT_SYNTH_01",
                "branch_id": "N00->N02",
                "step_order": 4,
                "time_from_root_ky": 0.7,
                "event_kind": "tone_drift",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_N02_CONCEPT_010_nom_sg_aff4"],
                "details": {"mechanism": "contour_simplification"},
            },
            {
                "event_id": "EVT_TLOSS_SYNTH_01",
                "branch_id": "N00->N02",
                "step_order": 5,
                "time_from_root_ky": 0.85,
                "event_kind": "tone_loss",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_N02_CONCEPT_010_nom_sg_aff4"],
                "details": {"mechanism": "stress_reanalysis"},
            },
        ]
    )
    events_path.write_text(json.dumps(events, ensure_ascii=False), encoding="utf-8")

    payload = extract_family_view_payload(bdir)
    c10_steps = [s for s in payload["derivation_steps"]["CONCEPT_010"] if s["branch_id"] == "N00->N02"]

    # 1) Multi-cell AFFIX collapsed into exactly ONE step with clean human summary (no S_F_ leak)
    aff_steps = [s for s in c10_steps if s["tag"] == "AFFIX"]
    assert len(aff_steps) == 1
    assert aff_steps[0]["affects_citation"] is True
    assert set(aff_steps[0]["affected_cells"]) == {"nom_sg", "acc_sg", "gen_sg", "loc_sg"}
    assert aff_steps[0]["affix"] == "-en"
    assert "Suffixation" in aff_steps[0]["summary"] and "-en" in aff_steps[0]["summary"]
    assert "S_F_" not in aff_steps[0]["summary"]
    assert "S_F_" in (aff_steps[0]["raw_note"] or "")

    # 2) Mid-branch mutated citation SUB and INS retained; oblique-only acc_sg SUB excluded
    eids = {s["event_id"] for s in c10_steps}
    assert "EVT_MUT_SUB_01" in eids
    assert "EVT_MUT_INS_01" in eids
    assert "EVT_OBL_ONLY_01" not in eids
    mut_sub = next(s for s in c10_steps if s["event_id"] == "EVT_MUT_SUB_01")
    mut_ins = next(s for s in c10_steps if s["event_id"] == "EVT_MUT_INS_01")
    assert "e > ə" in mut_sub["summary"]
    assert "Ø > j / a _" in mut_ins["summary"]

    # 3) Synthesized tonogenesis, tone_drift, and tone_loss steps present in chronological order
    synth_tags = [s["tag"] for s in c10_steps if s.get("synthesized")]
    assert synth_tags == ["TONOGENESIS", "TONE_DRIFT", "TONE_LOSS"]
    tloss = next(s for s in c10_steps if s["tag"] == "TONE_LOSS")
    assert "Tone loss" in tloss["summary"]
    assert any(e["kind"] == "tone_loss" for e in payload["events"])


def test_is_island_clade_inheritance_and_optional_tone_metadata(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify is_island propagates to descendants while branch.island_jump stays on the jump branch only."""
    import shutil

    bdir = tmp_path / "island_and_tone_meta"
    shutil.copytree(golden_bundle_dir, bdir)

    proto_path = bdir / "truth" / "proto_lexicons.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    for g in proto["node_geographies"]:
        g["island_jump"] = g["node_id"] == "N01"
    # Inject optional v0.2 lineage tone metadata
    proto["node_tone_metadata"] = {
        "L01": {
            "tone_regime": "simple",
            "tone_domain": "word_culminative",
            "affix_tone_policy": "toneless",
            "sandhi_regime": "meeussen",
        },
        "L02": {
            "tone_regime": "complex",
            "tone_domain": "omnisyllabic_contour",
            "affix_tone_policy": "stem_spread",
        },
    }
    proto_path.write_text(json.dumps(proto, ensure_ascii=False), encoding="utf-8")

    payload = extract_family_view_payload(bdir)
    nodes = {n["id"]: n for n in payload["tree"]["nodes"]}
    branches = {b["id"]: b for b in payload["tree"]["branches"]}

    # N01 jumped to an island; descendants L01 and L02 inherit is_island=True
    assert nodes["N00"]["is_island"] is False
    assert nodes["N01"]["is_island"] is True
    assert nodes["L01"]["is_island"] is True
    assert nodes["L02"]["is_island"] is True
    assert nodes["N02"]["is_island"] is False
    assert nodes["L03"]["is_island"] is False
    assert nodes["L04"]["is_island"] is False

    # branch.island_jump remains strictly True ONLY on the jump branch N00->N01
    assert branches["N00->N01"]["island_jump"] is True
    assert branches["N01->L01"]["island_jump"] is False
    assert branches["N01->L02"]["island_jump"] is False

    # Optional v0.2 tone metadata surfaced cleanly
    assert nodes["L01"]["tone_meta"] == {
        "tone_regime": "simple",
        "tone_domain": "word_culminative",
        "affix_tone_policy": "toneless",
        "sandhi_regime": "meeussen",
    }
    assert nodes["L02"]["tone_meta"]["tone_domain"] == "omnisyllabic_contour"
    assert payload["summary"]["tone_meta"]["tone_regime"] in ("simple", "complex")


def test_renderer_32inch_ux_controls_nomenclature_and_js_syntax(golden_bundle_dir: Path) -> None:
    """Verify fluid 1920px layout, map controls, unified morpheme chips, nomenclature, and JSC syntax."""
    from conlang_cognate_generation.viz.html_renderer import (
        _APP_SCRIPT_JS,
        _STANDALONE_THEME_FALLBACK_JS,
    )

    payload = extract_family_view_payload(golden_bundle_dir)
    payload["preset"] = "open"
    html_text = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)

    # Fluid 32-inch layout & no 360px map cap
    assert "max-w-[1920px]" in html_text
    assert "max-w-[360px]" not in html_text
    assert "decoration-dotted" not in html_text

    # Required interactive UX & linguistics nomenclature features
    for marker in (
        "sp-presentation-btn",
        "Presentation View",
        "sp-geo-mode-fit",
        "Fit Clade",
        "Full World (R=10)",
        "sp-map-expand-btn",
        "Expand Map",
        "sp-geo-zoom-in",
        "sp-geo-zoom-out",
        "sp-geo-zoom-reset",
        "relaxGeoLabels",
        "sp-clado-loan-arrow",
        "sp-geo-loan-arrow",
        "sp-geo-jump-arrow",
        "hasMiddleBranch",
        "sp-toggle-tech-ids",
        "Show technical IDs",
        "Open Dynamic Typology",
        "NOM.SG",
        "3SG.PRS",
        "isolating morphology profile",
        "Tied proto-candidates:",
        "Competing Proto-Form Candidates",
        "Unique (1 proto-form)",
        "Spatial Dispersal &amp; Geographic Isolation",
        "Ordered Sound Changes on Branch:",
    ):
        assert marker in html_text, f"Missing expected Stage 1B UI feature: {marker}"

    # Validate generated JavaScript syntax via macOS JavaScriptCore when available
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            for name, src in (("app.js", _APP_SCRIPT_JS), ("fallback.js", _STANDALONE_THEME_FALLBACK_JS)):
                p = Path(td) / name
                p.write_text(src, encoding="utf-8")
                res = subprocess.run(
                    [str(jsc), "-e", f"new Function(read({str(p)!r}));"],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, f"JSC syntax check failed for {name}: {res.stderr}"


# ---------------------------------------------------------------------------
# 9. v0.2 Audit Remediation Regressions (B7, B8, S12, S13, M11-M14)
# ---------------------------------------------------------------------------


def test_v02_b8_s12_s13_extractor_previews_tone_badges_and_root_first_leaf_roles(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """B8/S12/S13: 0 fabricated previews, TONE_DRIFT/TONE_LOSS badge promotion, root-first leaf slice roles."""
    import shutil
    from conlang_cognate_generation.viz.bundle_extractor import (
        _attach_branch_form_previews,
        _infer_leaf_slice_roles,
        _parse_single_note,
    )

    # 1. B8: _attach_branch_form_previews never fabricates intermediates after non-AFFIX or before LOAN/SUB.
    branch_map = {"N00->L01": {"parent_id": "N00", "child_id": "L01"}}
    forms_cmpd = {"N00": [{"form": "ka"}], "L01": [{"form": "u-pata"}]}
    steps_cmpd = [
        {"branch_id": "N00->L01", "tag": "COMPOUND", "affects_citation": True},
        {"branch_id": "N00->L01", "tag": "AFFIX", "affix": "u-", "affects_citation": True},
    ]
    _attach_branch_form_previews(steps_cmpd, forms_cmpd, branch_map)
    assert all("before_form" not in st and "after_form" not in st for st in steps_cmpd)

    forms_loan = {"N00": [{"form": "kobi"}], "L01": [{"form": "tama"}]}
    steps_loan = [
        {"branch_id": "N00->L01", "tag": "AFFIX", "affix": "-i", "affects_citation": True},
        {"branch_id": "N00->L01", "tag": "LOAN", "affects_citation": True},
    ]
    _attach_branch_form_previews(steps_loan, forms_loan, branch_map)
    assert all("before_form" not in st and "after_form" not in st for st in steps_loan)

    # Valid leading AFFIX + trailing FUSION preserves exact intermediate preview.
    forms_ok = {"N00": [{"form": "pata"}], "L01": [{"form": "patani"}]}
    steps_ok = [
        {"branch_id": "N00->L01", "tag": "AFFIX", "affix": "-ni", "affects_citation": True},
        {"branch_id": "N00->L01", "tag": "FUSION", "affects_citation": True},
    ]
    _attach_branch_form_previews(steps_ok, forms_ok, branch_map)
    assert steps_ok[0]["before_form"] == "pata" and steps_ok[0]["after_form"] == "pata-ni"
    assert steps_ok[1]["before_form"] == "pata-ni" and steps_ok[1]["after_form"] == "patani"

    # 2. S12: Raw trace edges for tone_drift (SUB) & tone_loss (DEL) promote to TONE_DRIFT / TONE_LOSS badges.
    bdir = tmp_path / "s12_badge_test"
    shutil.copytree(golden_bundle_dir, bdir)
    events_path = bdir / "truth" / "events.json"
    traces_path = bdir / "truth" / "derivation_traces.json"
    ev_data = json.loads(events_path.read_text(encoding="utf-8"))
    tr_data = json.loads(traces_path.read_text(encoding="utf-8"))

    ev_data["events"].extend(
        [
            {
                "event_id": "EVT_TDRIFT_EDGE",
                "branch_id": "N01->L01",
                "step_order": 5,
                "time_from_root_ky": 1.6,
                "event_kind": "tone_drift",
                "affected_concept_ids": ["CONCEPT_004"],
                "affected_form_ids": ["F_L01_CONCEPT_004"],
                "details": {"mechanism": "contour_drift"},
            },
            {
                "event_id": "EVT_TLOSS_EDGE",
                "branch_id": "N01->L01",
                "step_order": 6,
                "time_from_root_ky": 1.9,
                "event_kind": "tone_loss",
                "affected_concept_ids": ["CONCEPT_004"],
                "affected_form_ids": ["F_L01_CONCEPT_004"],
                "details": {"mechanism": "tonoexodus"},
            },
        ]
    )
    tr_data["edges"].extend(
        [
            {
                "edge_id": "EDGE_TDRIFT_1",
                "branch_id": "N01->L01",
                "event_id": "EVT_TDRIFT_EDGE",
                "tag": "SUB",
                "source_form_id": "F_L01_CONCEPT_004",
                "target_form_id": "F_L01_CONCEPT_004",
                "source_tone_ids": ["T1"],
                "target_tone_ids": ["T1"],
                "note": "tone_drift:B:⁵⁵>⁵³",
            },
            {
                "edge_id": "EDGE_TLOSS_1",
                "branch_id": "N01->L01",
                "event_id": "EVT_TLOSS_EDGE",
                "tag": "DEL",
                "source_form_id": "F_L01_CONCEPT_004",
                "target_form_id": "F_L01_CONCEPT_004",
                "source_tone_ids": ["T1"],
                "target_tone_ids": [],
                "note": "tonoexodus: tone H (⁵) lost",
            },
        ]
    )
    events_path.write_text(json.dumps(ev_data, ensure_ascii=False), encoding="utf-8")
    traces_path.write_text(json.dumps(tr_data, ensure_ascii=False), encoding="utf-8")

    payload_s12 = extract_family_view_payload(bdir)
    c4_steps = [s for s in payload_s12["derivation_steps"]["CONCEPT_004"] if s["branch_id"] == "N01->L01"]
    tdrift_step = next(s for s in c4_steps if s["event_id"] == "EVT_TDRIFT_EDGE")
    tloss_step = next(s for s in c4_steps if s["event_id"] == "EVT_TLOSS_EDGE")
    assert tdrift_step["tag"] == "TONE_DRIFT"
    assert tloss_step["tag"] == "TONE_LOSS"
    assert not tloss_step["summary"].startswith("tonoexodus:")

    # Clean onset register split formatting (no raw ASCII '->')
    onset_summary, _, _ = _parse_single_note("onset register split -> B1 (⁵⁵)", "TRANSPHON")
    assert "->" not in onset_summary

    # 3. S13: Root-first _infer_leaf_slice_roles on `mola-ru` and `sa³³ma³³-ni` -> ['root', 'suffix']
    mola_slices = [
        {"start": 1, "end": 4, "etymon": "ETY_ROOT_008"},
        {"start": 6, "end": 7, "etymon": "ETY_AFF_008"},
    ]
    _infer_leaf_slice_roles(["m", "o", "l", "a", "-", "r", "u"], mola_slices)
    assert [sl["role"] for sl in mola_slices] == ["root", "suffix"]

    sama_slices = [
        {"start": 1, "end": 6, "etymon": "COG_007"},
        {"start": 8, "end": 9, "etymon": "COG_099"},
    ]
    _infer_leaf_slice_roles(["s", "a", "³³", "m", "a", "³³", "-", "n", "i"], sama_slices)
    assert [sl["role"] for sl in sama_slices] == ["root", "suffix"]

    # Golden fixture has 0 no-root leaf forms in both full and blind modes
    golden_payload = extract_family_view_payload(golden_bundle_dir)
    for cid, by_node in golden_payload["forms"].items():
        for nid, flist in by_node.items():
            for frec in flist:
                roles = [sl["role"] for sl in frec["slices"]]
                assert "root" in roles, f"Missing root role on {cid}/{nid}: {roles}"


def test_v02_b7_s13_geo_pan_wiring_and_zero_cladogram_collisions(golden_bundle_dir: Path) -> None:
    """B7/S13: Persistent #sp-geo-wrap pan/wheel wiring + 0 cladogram collisions verified in JSC."""
    from conlang_cognate_generation.viz.html_renderer import _APP_SCRIPT_JS

    payload = extract_family_view_payload(golden_bundle_dir)
    html_text = render_family_inspector_html(payload, antigravity_ui=True)

    # B7: pan & wheel listeners bound once on persistent #sp-geo-wrap with pointer capture
    assert "geoWrap.dataset.panWired === '1'" in html_text
    assert "geoWrap.setPointerCapture(ev.pointerId)" in html_text
    assert "geoWrap.addEventListener('wheel'" in html_text

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if not jsc.is_file():
        return

    import tempfile

    # Run JSC harness testing:
    # (a) B7: continuous multi-tick pointer drag on #sp-geo-wrap keeps updating geoPanX/geoPanY
    #     even as innerHTML is replaced on every tick, and wheel calls updateGeoSvgOnly without error.
    # (b) S13: buildCladogramSvg produces 0 text-text / text-branch / text-dot collisions on
    #     SYNTH_GOLDEN_001, a crowded short-branch chain, and a 5-way polytomy.
    harness = r"""
    const fsSrc = read(APP_JS_PATH);
    const payloadObj = JSON.parse(read(PAYLOAD_PATH));

    // Extract pure buildCladogramSvg & wireGeoPanZoom helpers via instrumented IIFE mock DOM
    const listeners = {};
    const wrapEl = {
      id: 'sp-geo-wrap',
      dataset: {},
      style: {},
      classList: { add() {}, remove() {}, toggle() {} },
      innerHTML: '<svg id="sp-geo-svg" viewBox="0 0 640 520"></svg>',
      captured: null,
      setPointerCapture(id) { this.captured = id; },
      releasePointerCapture(id) { if (this.captured === id) this.captured = null; },
      hasPointerCapture(id) { return this.captured === id; },
      addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
      querySelectorAll() { return []; },
      querySelector(sel) {
        if (sel === '#sp-geo-svg') return {
          getBoundingClientRect() { return { width: 640, height: 520, left: 0, top: 0 }; },
          style: {},
        };
        return null;
      },
      getBoundingClientRect() { return { width: 640, height: 520, left: 0, top: 0 }; },
    };

    // Instrument the app script to expose state, wireGeoPanZoom, and buildCladogramSvg
    const exposed = fsSrc.replace(
      "  boot();",
      "  globalThis.__SP_TEST__ = { state, wireGeoPanZoom, buildCladogramSvg, updateGeoSvgOnly };"
    );
    globalThis.window = globalThis;
    globalThis.getComputedStyle = function() {
      return { getPropertyValue() { return '#3b82f6'; } };
    };
    globalThis.document = {
      getElementById(id) {
        if (id === 'sp-geo-wrap') return wrapEl;
        return null;
      },
      querySelectorAll() { return []; },
      addEventListener() {},
      documentElement: { style: { setProperty() {} } },
    };
    globalThis.addEventListener = function() {};
    eval(exposed);

    const api = globalThis.__SP_TEST__;
    api.state.data = { families: [payloadObj] };
    api.state.familyIdx = 0;
    api.state.geoZoom = 2.0;
    api.state.geoPanX = 0;
    api.state.geoPanY = 0;

    // B7 test: wire once, pointerdown, 3 pointermove ticks (each rewrites wrapEl.innerHTML), pointerup
    api.wireGeoPanZoom(payloadObj);
    if (wrapEl.dataset.panWired !== '1') throw new Error('panWired not set');
    const downFn = (listeners['pointerdown'] || [])[0];
    const moveFn = (listeners['pointermove'] || [])[0];
    const upFn = (listeners['pointerup'] || [])[0];
    const wheelFn = (listeners['wheel'] || [])[0];
    if (!downFn || !moveFn || !upFn || !wheelFn) throw new Error('Missing geo pan/wheel listeners');

    downFn({ button: 0, pointerId: 7, clientX: 100, clientY: 100, target: { closest: () => null }, preventDefault() {} });
    if (wrapEl.captured !== 7) throw new Error('Pointer capture not acquired on #sp-geo-wrap');
    moveFn({ pointerId: 7, clientX: 130, clientY: 120 });
    const pan1X = api.state.geoPanX;
    moveFn({ pointerId: 7, clientX: 170, clientY: 140 });
    const pan2X = api.state.geoPanX;
    moveFn({ pointerId: 7, clientX: 210, clientY: 160 });
    const pan3X = api.state.geoPanX;
    upFn({ pointerId: 7 });
    if (!(pan1X !== 0 && pan2X !== pan1X && pan3X !== pan2X)) {
      throw new Error('B7 drag stalled across innerHTML re-renders: ' + [pan1X, pan2X, pan3X].join(','));
    }
    const zBefore = api.state.geoZoom;
    wheelFn({ deltaY: -100, preventDefault() {} });
    if (!(api.state.geoZoom > zBefore)) throw new Error('B7 wheel zoom failed');

    // S13 test: parse rendered SVG <text> boxes and verify 0 text-text overlaps on golden + short-branch + 5-way polytomy
    function checkCladoOverlaps(fam, label) {
      const svg = api.buildCladogramSvg(fam, fam.tree.root_depth_ky || 3.0);
      const textRe = /<text\b([^>]*)>([^<]*)<\/text>/g;
      const boxes = [];
      let m;
      while ((m = textRe.exec(svg)) !== null) {
        const attrs = m[1];
        const txt = m[2].replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>');
        const xm = /\bx="([^"]+)"/.exec(attrs);
        const ym = /\by="([^"]+)"/.exec(attrs);
        if (!xm || !ym) continue;
        const x = parseFloat(xm[1]);
        const y = parseFloat(ym[1]);
        const fsM = /font-size="([^"]+)"/.exec(attrs);
        const fs = fsM ? parseFloat(fsM[1]) : 11;
        const anchorM = /text-anchor="([^"]+)"/.exec(attrs);
        const anchor = anchorM ? anchorM[1] : 'start';
        const w = txt.length * fs * 0.56;
        const h = fs * 1.05;
        let x1 = x;
        if (anchor === 'middle') x1 = x - w / 2;
        else if (anchor === 'end') x1 = x - w;
        boxes.push({ txt, x1, y1: y - h * 0.85, x2: x1 + w, y2: y + h * 0.15 });
      }
      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const a = boxes[i], b = boxes[j];
          const ox = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
          const oy = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
          if (ox > 0.5 && oy > 0.5) {
            throw new Error('Cladogram text overlap in ' + label + ': ' + a.txt + ' vs ' + b.txt);
          }
        }
      }
    }

    checkCladoOverlaps(payloadObj, 'SYNTH_GOLDEN_001');

    // Synthetic 5-way polytomy
    const polyFam = {
      tree: {
        root_id: 'N00',
        root_depth_ky: 3.0,
        nodes: [
          { id: 'N00', is_root: true, is_leaf: false, t_start_ky: 0, t_end_ky: 0, y_order: 2.0 },
          { id: 'L01', is_root: false, is_leaf: true, t_start_ky: 0, t_end_ky: 3.0, y_order: 0.0 },
          { id: 'L02', is_root: false, is_leaf: true, t_start_ky: 0, t_end_ky: 3.0, y_order: 1.0 },
          { id: 'L03', is_root: false, is_leaf: true, t_start_ky: 0, t_end_ky: 3.0, y_order: 2.0 },
          { id: 'L04', is_root: false, is_leaf: true, t_start_ky: 0, t_end_ky: 3.0, y_order: 3.0 },
          { id: 'L05', is_root: false, is_leaf: true, t_start_ky: 0, t_end_ky: 3.0, y_order: 4.0 },
        ],
        branches: ['L01','L02','L03','L04','L05'].map((lid) => ({
          id: 'N00->' + lid, parent_id: 'N00', child_id: lid, t_start_ky: 0, t_end_ky: 3.0, rule_count: 4, is_terminal: true,
        })),
      },
      loans: [],
    };
    checkCladoOverlaps(polyFam, '5-way-polytomy');

    // Synthetic short-branch internal chain
    const shortFam = {
      tree: {
        root_id: 'N00',
        root_depth_ky: 4.0,
        nodes: [
          { id: 'N00', is_root: true, is_leaf: false, t_start_ky: 0, t_end_ky: 0, y_order: 1.5 },
          { id: 'N01', is_root: false, is_leaf: false, t_start_ky: 0, t_end_ky: 0.15, y_order: 0.5 },
          { id: 'N02', is_root: false, is_leaf: false, t_start_ky: 0.15, t_end_ky: 0.30, y_order: 1.0 },
          { id: 'L01', is_root: false, is_leaf: true, t_start_ky: 0.15, t_end_ky: 4.0, y_order: 0.0 },
          { id: 'L02', is_root: false, is_leaf: true, t_start_ky: 0.30, t_end_ky: 4.0, y_order: 1.0 },
          { id: 'L03', is_root: false, is_leaf: true, t_start_ky: 0.30, t_end_ky: 4.0, y_order: 2.0 },
          { id: 'L04', is_root: false, is_leaf: true, t_start_ky: 0, t_end_ky: 4.0, y_order: 3.0 },
        ],
        branches: [
          { id: 'N00->N01', parent_id: 'N00', child_id: 'N01', t_start_ky: 0, t_end_ky: 0.15, rule_count: 1, is_terminal: false },
          { id: 'N01->L01', parent_id: 'N01', child_id: 'L01', t_start_ky: 0.15, t_end_ky: 4.0, rule_count: 3, is_terminal: true },
          { id: 'N01->N02', parent_id: 'N01', child_id: 'N02', t_start_ky: 0.15, t_end_ky: 0.30, rule_count: 2, is_terminal: false },
          { id: 'N02->L02', parent_id: 'N02', child_id: 'L02', t_start_ky: 0.30, t_end_ky: 4.0, rule_count: 5, is_terminal: true },
          { id: 'N02->L03', parent_id: 'N02', child_id: 'L03', t_start_ky: 0.30, t_end_ky: 4.0, rule_count: 6, is_terminal: true },
          { id: 'N00->L04', parent_id: 'N00', child_id: 'L04', t_start_ky: 0, t_end_ky: 4.0, rule_count: 4, is_terminal: true },
        ],
      },
      loans: [],
    };
    checkCladoOverlaps(shortFam, 'short-branch-chain');
    print('OK_B7_S13');
    """

    with tempfile.TemporaryDirectory() as td:
        app_p = Path(td) / "app.js"
        pay_p = Path(td) / "payload.json"
        app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
        pay_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        script = (
            f"const APP_JS_PATH = {str(app_p)!r};\n"
            f"const PAYLOAD_PATH = {str(pay_p)!r};\n"
            + harness
        )
        res = subprocess.run([str(jsc), "-e", script], capture_output=True, text=True)
        assert res.returncode == 0, f"JSC B7/S13 harness failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_B7_S13" in res.stdout


# ---------------------------------------------------------------------------
# 10. Mobile, Touch, Responsive Tables & Standalone Public Web Mode Tests
# ---------------------------------------------------------------------------


def test_mobile_responsive_css_accessibility_and_standalone_theme_markers(
    six_preset_bundles: list[tuple[str, Path]],
) -> None:
    """Verify viewport-fit=cover, coarse pointer 44px targets, 16px iOS guard, ARIA tablist, sticky tables, and standalone theme."""
    bundle_dirs = [path for _, path in six_preset_bundles]
    multi_payload = extract_multi_family_payload(bundle_dirs)

    standalone_html = render_family_inspector_html(multi_payload, antigravity_ui=False)
    ag_html = render_family_inspector_html(multi_payload, antigravity_ui=True)

    for html_text in (standalone_html, ag_html):
        _assert_antigravity_token_hygiene(html_text)
        assert 'content="width=device-width, initial-scale=1.0, viewport-fit=cover"' in html_text
        assert '<style id="sp-responsive-css">' in html_text
        assert "env(safe-area-inset-left, 0px)" in html_text
        assert "env(safe-area-inset-bottom, 0px)" in html_text
        assert "@media (pointer: coarse)" in html_text
        assert "min-block-size: 44px;" in html_text
        assert "min-inline-size: 44px;" in html_text
        assert "@media (max-width: 639px)" in html_text
        assert "font-size: 16px;" in html_text
        assert "text-wrap: balance;" in html_text
        assert "overflow-wrap: break-word;" in html_text
        assert "touch-action: none;" in html_text
        # Zero page-level horizontal clipping on html/body
        assert "overflow-x: hidden" not in html_text

        # Accessible tablist, sticky table regions, touch hitboxes, and mobile controls
        for marker in (
            'role="tablist"',
            'aria-label="Inspector sections"',
            'role="tab"',
            'role="tabpanel"',
            'border-block-end: 3px solid var(--primary)',
            'sp-mobile-header-btn',
            'sp-family-select',
            'data-phylo-view',
            'sp-clado-scroll-btn',
            'sp-clado-fit-btn',
            'sp-phylo-jump-bar',
            'sp-node-inspector',
            'sp-back-to-diagram-btn',
            'data-concept-pane',
            'sp-back-to-forms-btn',
            'sp-oracle-matrix',
            'sp-oracle-detail',
            'sp-back-to-matrix-btn',
            'sp-table-scroll',
            'sp-sticky-table',
            'role="region" tabindex="0"',
            'aria-label="Zoom in map"',
            'aria-label="Zoom out map"',
            'aria-label="Switch color theme"',
            'min-w-[480px]',
            'r="15" fill="transparent"',
            'stroke="transparent" stroke-width="16"',
        ):
            assert marker in html_text, f"Missing responsive/accessibility marker: {marker}"

    # Standalone theme API & fallback tokens present ONLY when antigravity_ui=False
    for standalone_marker in (
        "applyStandaloneThemeFallback",
        "window.__SYNTHPHYLO_STANDALONE__ = true",
        "window.__setSynthPhyloTheme = function",
        "synthphylo-theme",
        "DARK_TOKENS",
    ):
        assert standalone_marker in standalone_html
        assert standalone_marker not in ag_html


def test_jsc_mobile_gestures_standalone_theme_and_zero_collisions(
    six_preset_bundles: list[tuple[str, Path]],
    tmp_path: Path,
) -> None:
    """Headless JSC behavioral check: standalone theme, 2-finger pinch-to-zoom, mobile toggles, XSS, and 0 SVG collisions."""
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if not jsc.is_file():
        return

    from conlang_cognate_generation.viz.html_renderer import (
        _APP_SCRIPT_JS,
        _STANDALONE_THEME_FALLBACK_JS,
    )

    # Expand 6 presets with 2 additional larger 12-leaf families (open & tonal) -> 8 total families
    bundle_dirs = [path for _, path in six_preset_bundles]
    for extra_idx, (preset_name, fam_id) in enumerate(
        ((PresetName.OPEN.value, "FAM_OPEN_12"), (PresetName.HIGH_CONTACT_SPRACHBUND.value, "FAM_SPRACHBUND_12"))
    ):
        base = SimulationConfig.from_preset(preset_name)
        cfg = base.model_copy(
            update={
                "family_id": fam_id,
                "seed": 910 + extra_idx,
                "tree": base.tree.model_copy(update={"num_leaves": 12}),
                "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 12}),
                "emit_workbench_payload": False,
            }
        )
        bundle = simulate_family(cfg)
        exported = export_simulation_bundle(
            bundle,
            tmp_path,
            emit_workbench_payload=False,
            export_paradigms=cfg.morphology.export_paradigms,
            export_schemas=False,
        )
        bundle_dirs.append(exported.bundle_root)

    multi_payload = extract_multi_family_payload(bundle_dirs)
    # Inject XSS string in one concept name to confirm zero raw script leaks in rendered HTML
    multi_payload["families"][0]["concepts"][0]["name"] = "<script>alert('xss')</script>"

    harness = r"""
    const fbSrc = read(FB_JS_PATH);
    const appSrc = read(APP_JS_PATH);
    const multi = JSON.parse(read(PAYLOAD_PATH));

    // Verify JSC syntax of both scripts
    new Function(fbSrc);
    new Function(appSrc);

    const lsStore = {};
    const styleProps = {};
    const attrs = {};
    const winListeners = {};
    let mediaCb = null;

    globalThis.window = globalThis;
    globalThis.addEventListener = function(type, fn) {
      (winListeners[type] = winListeners[type] || []).push(fn);
    };
    globalThis.dispatchEvent = function(ev) {
      (winListeners[ev.type] || []).forEach(fn => fn(ev));
    };
    globalThis.localStorage = {
      getItem(k) { return Object.prototype.hasOwnProperty.call(lsStore, k) ? lsStore[k] : null; },
      setItem(k, v) { lsStore[k] = String(v); },
    };
    globalThis.matchMedia = function(q) {
      return {
        matches: false,
        media: q,
        addEventListener(t, fn) { if (t === 'change') mediaCb = fn; },
      };
    };
    globalThis.getComputedStyle = function() {
      return { getPropertyValue(k) { return styleProps[k] || ''; } };
    };
    globalThis.Event = function(type) { this.type = type; };

    const wrapListeners = {};
    const wrapEl = {
      id: 'sp-geo-wrap',
      dataset: {},
      style: {},
      classList: { add() {}, remove() {}, toggle() {} },
      innerHTML: '',
      captured: null,
      setPointerCapture(id) { this.captured = id; },
      releasePointerCapture(id) { if (this.captured === id) this.captured = null; },
      addEventListener(type, fn) { (wrapListeners[type] = wrapListeners[type] || []).push(fn); },
      querySelectorAll() { return []; },
      getBoundingClientRect() { return { width: 360, height: 292.5, left: 0, top: 0 }; },
    };
    const headerEl = { innerHTML: '', querySelectorAll() { return []; } };
    const contentEl = { innerHTML: '', setAttribute() {}, querySelectorAll() { return []; } };

    globalThis.document = {
      title: 'SynthPhylo Mobile Audit',
      readyState: 'complete',
      documentElement: {
        style: { setProperty(k, v) { styleProps[k] = v; } },
        setAttribute(k, v) { attrs[k] = v; },
        getAttribute(k) { return attrs[k] || null; },
      },
      getElementById(id) {
        if (id === 'sp-geo-wrap') return wrapEl;
        if (id === 'sp-header') return headerEl;
        if (id === 'sp-content') return contentEl;
        if (id === 'sp-geo-svg') return { getBoundingClientRect() { return { width: 360, height: 292.5, left: 0, top: 0 }; }, classList: { add() {}, remove() {} } };
        return null;
      },
      querySelectorAll() { return []; },
      addEventListener() {},
    };
    globalThis.innerWidth = 375;

    // 1. Standalone theme behavior
    eval(fbSrc);
    if (window.__SYNTHPHYLO_STANDALONE__ !== true) throw new Error('Standalone flag missing');
    if (attrs['data-sp-theme'] !== 'light') throw new Error('Expected initial light theme');
    mediaCb({ matches: true });
    if (attrs['data-sp-theme'] !== 'dark') throw new Error('matchMedia dark transition failed');
    window.__setSynthPhyloTheme('dark');
    if (lsStore['synthphylo-theme'] !== 'dark') throw new Error('localStorage theme save failed');

    // 2. App state, mobile toggles, XSS safety, and 0 SVG label collisions across 8 families
    const exposed = appSrc.replace(
      "  boot();",
      "  globalThis.__SP_MOB__ = { state, initFamilyDefaults, renderHeader, renderPhyloTab, renderConceptTab, renderParadigmTab, renderOracleTab, buildCladogramSvg, buildGeoMapSvg, wireGeoPanZoom };"
    );
    eval(exposed);
    const app = globalThis.__SP_MOB__;
    app.state.families = multi.families;

    function countTextOverlaps(svg, isGeo) {
      const textRe = /<text\b([^>]*)>([^<]*)<\/text>/g;
      const boxes = [];
      let m;
      while ((m = textRe.exec(svg)) !== null) {
        const attrsStr = m[1];
        const txt = m[2].replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>');
        if (isGeo && (txt.startsWith('t = ') || txt.startsWith('Mainland R=') || txt === '★')) continue;
        const xm = /\bx="([^"]+)"/.exec(attrsStr);
        const ym = /\by="([^"]+)"/.exec(attrsStr);
        if (!xm || !ym) continue;
        const x = parseFloat(xm[1]), y = parseFloat(ym[1]);
        const fsM = /font-size="([^"]+)"/.exec(attrsStr);
        const fs = fsM ? parseFloat(fsM[1]) : 11;
        const anchorM = /text-anchor="([^"]+)"/.exec(attrsStr);
        const anchor = anchorM ? anchorM[1] : 'start';
        const w = txt.length * fs * 0.56;
        const h = fs * 1.05;
        let x1 = x;
        if (anchor === 'middle') x1 = x - w / 2;
        else if (anchor === 'end') x1 = x - w;
        boxes.push({ txt, x1, y1: y - h * 0.85, x2: x1 + w, y2: y + h * 0.15 });
      }
      let overlaps = 0;
      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const a = boxes[i], b = boxes[j];
          const ox = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
          const oy = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
          if (ox > 0.5 && oy > 0.5) overlaps++;
        }
      }
      return overlaps;
    }

    for (let i = 0; i < multi.families.length; i++) {
      app.state.familyIdx = i;
      const fam = multi.families[i];
      app.initFamilyDefaults(fam);
      app.renderHeader();
      if (!headerEl.innerHTML.includes('sp-theme-btn')) throw new Error('Theme button missing in standalone header');
      const tabsHtml = [
        app.renderPhyloTab(fam),
        app.renderConceptTab(fam),
        app.renderParadigmTab(fam),
        app.renderOracleTab(fam),
      ].join('\n');
      if (tabsHtml.includes("<script>alert('xss')</script>")) {
        throw new Error('Unescaped XSS found in rendered tab HTML');
      }
      if (countTextOverlaps(app.buildCladogramSvg(fam), false) !== 0) {
        throw new Error('Cladogram label overlap in ' + fam.family_id);
      }
      app.state.timeKy = fam.tree.root_depth_ky || 1.0;
      if (countTextOverlaps(app.buildGeoMapSvg(fam).svg, true) !== 0) {
        throw new Error('Geo map label overlap in ' + fam.family_id);
      }
    }

    // 3. Mobile view toggle state transitions
    app.state.familyIdx = 0;
    app.initFamilyDefaults(multi.families[0]);
    app.state.mobilePhyloView = 'tree';
    const treeOnly = app.renderPhyloTab(multi.families[0]);
    if (!treeOnly.includes('data-phylo-view="tree" aria-pressed="true"')) throw new Error('mobilePhyloView tree state failed');
    app.state.mobileTreeFit = true;
    if (!app.buildCladogramSvg(multi.families[0]).includes('min-w-0')) throw new Error('mobileTreeFit toggle failed');
    app.state.mobileTreeFit = false;

    app.state.mobileConceptPane = 'trace';
    const traceView = app.renderConceptTab(multi.families[0]);
    if (!traceView.includes('data-concept-pane="trace" aria-pressed="true"')) throw new Error('mobileConceptPane trace failed');

    // 4. 1-finger pan + 2-finger pinch-to-zoom + 2->1 lift + dblclick reset
    app.wireGeoPanZoom(multi.families[0]);
    const pDown = wrapListeners['pointerdown'][0];
    const pMove = wrapListeners['pointermove'][0];
    const pUp = wrapListeners['pointerup'][0];
    const dblFn = wrapListeners['dblclick'][0];

    pDown({ button: 0, pointerId: 1, clientX: 100, clientY: 150, target: { closest: () => null } });
    pMove({ pointerId: 1, clientX: 120, clientY: 160 });
    if (!(app.state.geoPanX > 0 && app.state.geoPanY > 0)) throw new Error('1-finger pan failed');
    pDown({ button: 0, pointerId: 2, clientX: 220, clientY: 160, target: { closest: () => null } });
    pMove({ pointerId: 1, clientX: 60, clientY: 170 });
    pMove({ pointerId: 2, clientX: 260, clientY: 170 });
    if (!(app.state.geoZoom > 1.5 && app.state.geoZoom <= 6.0)) throw new Error('2-finger pinch zoom failed: ' + app.state.geoZoom);
    pUp({ pointerId: 2, clientX: 260, clientY: 170 });
    pUp({ pointerId: 1, clientX: 60, clientY: 170 });
    dblFn({ target: { closest: () => null } });
    if (app.state.geoZoom !== 1.0 || app.state.geoPanX !== 0.0 || app.state.geoPanY !== 0.0) {
      throw new Error('dblclick reset failed');
    }
    print('OK_MOBILE_ALL_8');
    """

    app_p = tmp_path / "app_mobile.js"
    fb_p = tmp_path / "fb_mobile.js"
    pay_p = tmp_path / "payload_mobile.json"
    app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
    fb_p.write_text(_STANDALONE_THEME_FALLBACK_JS, encoding="utf-8")
    pay_p.write_text(json.dumps(multi_payload, ensure_ascii=False), encoding="utf-8")

    script = (
        f"const FB_JS_PATH = {str(fb_p)!r};\n"
        f"const APP_JS_PATH = {str(app_p)!r};\n"
        f"const PAYLOAD_PATH = {str(pay_p)!r};\n"
        + harness
    )
    res = subprocess.run([str(jsc), "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"JSC mobile audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert "OK_MOBILE_ALL_8" in res.stdout


# ---------------------------------------------------------------------------
# 11. SynthPhylo v0.3 Macro-Diachronic Metadata, Provenance & XSS Tests
# ---------------------------------------------------------------------------


def test_v03_macro_diachronic_extraction_previews_and_xss_safe_rendering(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify v0.3 extraction (prestige, stress/syllable, marginal, areal/linkage, Wanderwort, gram, class_id) & XSS-safe HTML/JS."""
    import shutil
    from conlang_cognate_generation.viz.bundle_extractor import _attach_branch_form_previews
    from conlang_cognate_generation.viz.html_renderer import _APP_SCRIPT_JS

    bdir = tmp_path / "v03_bundle"
    shutil.copytree(golden_bundle_dir, bdir)

    # 1. Inject v0.3 node metadata into truth/proto_lexicons.json
    proto_path = bdir / "truth" / "proto_lexicons.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    for g in proto["node_geographies"]:
        if g["node_id"] == "N01":
            g["prestige_score"] = 0.8
        elif g["node_id"] == "L01":
            g["prestige_score"] = -0.35
        else:
            g["prestige_score"] = 0.0
    proto["node_stress_systems"] = {"N00": "weight_sensitive", "N01": "initial", "L01": "initial"}
    proto["node_syllable_grammars"] = {
        "N00": {"max_onset": 2, "max_coda": 1},
        "N01": {"max_onset": 2, "max_coda": 0},
        "L01": {"max_onset": 1, "max_coda": 0},
    }
    proto["node_marginal_inventories"] = {"L01": ["f", "θ"]}
    proto_path.write_text(json.dumps(proto, ensure_ascii=False), encoding="utf-8")

    # 2. Inject v0.3 areal & linkage provenance into truth/branch_rules.json
    rules_path = bdir / "truth" / "branch_rules.json"
    rules_data = json.loads(rules_path.read_text(encoding="utf-8"))
    rules_data["rules"].extend(
        [
            {
                "rule_id": "R_V03_AREAL",
                "branch_id": "N00->N01",
                "step_order": 90,
                "time_from_root_ky": 0.6,
                "rule_family": "lenition",
                "target_predicate": {"continuant": "-"},
                "feature_delta": {"voiced": "+"},
                "left_context_predicate": {},
                "right_context_predicate": {},
                "syllable_position": "intervocalic",
                "dsl_projection": "p > b / V _ V",
                "referenced_class_ids": [],
                "affected_form_count": 3,
                "caused_merger": False,
                "caused_split": False,
                "caused_tonogenesis": False,
                "areal_source_branch_id": "N00->N02",
                "areal_source_rule_id": "R_SRC_02",
            },
            {
                "rule_id": "R_V03_LINKAGE",
                "branch_id": "N01->L01",
                "step_order": 91,
                "time_from_root_ky": 1.3,
                "rule_family": "vowel_shift",
                "target_predicate": {"syllabic": "+"},
                "feature_delta": {"high": "+"},
                "left_context_predicate": {},
                "right_context_predicate": {},
                "syllable_position": "any",
                "dsl_projection": "e > i",
                "referenced_class_ids": [],
                "affected_form_count": 2,
                "caused_merger": False,
                "caused_split": False,
                "caused_tonogenesis": False,
                "linkage_group_id": "LINK_N01_1",
                "linkage_origin_branch_id": "N01->L02",
            },
        ]
    )
    rules_path.write_text(json.dumps(rules_data, ensure_ascii=False), encoding="utf-8")

    # 3. Inject v0.3 events & trace edges (prosody_shift, Wanderwort loan, grammaticalized affix, class_migration/contagion, core_colex_shift)
    events_path = bdir / "truth" / "events.json"
    traces_path = bdir / "truth" / "derivation_traces.json"
    ev_data = json.loads(events_path.read_text(encoding="utf-8"))
    tr_data = json.loads(traces_path.read_text(encoding="utf-8"))

    ev_data["events"].extend(
        [
            {
                "event_id": "EVT_V03_PROSODY",
                "branch_id": "N00->N01",
                "step_order": 92,
                "time_from_root_ky": 0.75,
                "event_kind": "prosody_shift",
                "affected_concept_ids": ["CONCEPT_001"],
                "affected_form_ids": ["F_N01_CONCEPT_001"],
                "details": {
                    "previous_stress_system": "weight_sensitive",
                    "reanalyzed_stress_system": "initial",
                    "previous_max_coda": 2,
                    "max_coda": 0,
                    "reason": "coda_erosion",
                },
            },
            {
                "event_id": "EVT_V03_WW_LOAN",
                "branch_id": "N01->L01",
                "step_order": 93,
                "time_from_root_ky": 1.75,
                "event_kind": "borrowing",
                "donor_node_id": "L03",
                "affected_concept_ids": ["CONCEPT_014"],
                "affected_form_ids": ["F_L01_CONCEPT_014"],
                "details": {
                    "wanderwort_chain_id": "WW_EVT_1",
                    "wanderwort_hop": 1,
                    "phonotactic_repairs": 2,
                    "repair_strategy": "epenthesis",
                    "imported_marginal_segments": "f",
                },
            },
            {
                "event_id": "EVT_V03_GRAM_AFFIX",
                "branch_id": "N01->L01",
                "step_order": 94,
                "time_from_root_ky": 1.85,
                "event_kind": "morphology",
                "affected_concept_ids": ["CONCEPT_007"],
                "affected_form_ids": ["F_L01_CONCEPT_007"],
                "details": {
                    "operation": "clade_suffix",
                    "grammaticalized": True,
                    "grammaticalized_from_etymon_id": "ETY_ROOT_005",
                    "grammaticalized_from_concept_id": "CONCEPT_005",
                    "grammaticalized_source_form": "mens",
                },
            },
            {
                "event_id": "EVT_V03_CLASS_MIG",
                "branch_id": "N01->L01",
                "step_order": 95,
                "time_from_root_ky": 1.9,
                "event_kind": "morphology",
                "affected_concept_ids": ["CONCEPT_011", "CONCEPT_012"],
                "affected_form_ids": ["F_L01_CONCEPT_011_nom_sg", "F_L01_CONCEPT_012_nom_sg"],
                "details": {
                    "operation": "analogical_leveling",
                    "class_migrations_count": 1,
                    "contagion_boosted_count": 1,
                },
            },
            {
                "event_id": "EVT_V03_COLEX",
                "branch_id": "N01->L01",
                "step_order": 96,
                "time_from_root_ky": 1.95,
                "event_kind": "semantic_shift",
                "affected_concept_ids": ["CONCEPT_015"],
                "affected_form_ids": ["F_L01_CONCEPT_015"],
                "details": {
                    "mechanism": "core_colex_shift",
                    "source_core_concept_id": "CONCEPT_014",
                },
            },
        ]
    )
    tr_data["edges"].extend(
        [
            {
                "edge_id": "EDGE_V03_WW",
                "branch_id": "N01->L01",
                "event_id": "EVT_V03_WW_LOAN",
                "tag": "LOAN",
                "source_form_id": "F_L03_CONCEPT_014",
                "target_form_id": "F_L01_CONCEPT_014",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "loan:donor=L03:mode=stratified:cryptic=False:nativized=0",
            },
            {
                "edge_id": "EDGE_V03_GRAM",
                "branch_id": "N01->L01",
                "event_id": "EVT_V03_GRAM_AFFIX",
                "tag": "AFFIX",
                "source_form_id": "F_N01_CONCEPT_007",
                "target_form_id": "F_L01_CONCEPT_007",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2", "S3"],
                "note": "clade_suffix:me:added=S_F_L01_CONCEPT_007_aff_0:gram_from=ETY_ROOT_005",
            },
            {
                "edge_id": "EDGE_V03_CMIG",
                "branch_id": "N01->L01",
                "event_id": "EVT_V03_CLASS_MIG",
                "tag": "ANALOGY",
                "source_form_id": "F_N01_CONCEPT_011_nom_sg",
                "target_form_id": "F_L01_CONCEPT_011_nom_sg",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "class_migration:cls_minor->cls_major",
            },
            {
                "edge_id": "EDGE_V03_CONTAGION",
                "branch_id": "N01->L01",
                "event_id": "EVT_V03_CLASS_MIG",
                "tag": "ANALOGY",
                "source_form_id": "F_N01_CONCEPT_011_nom_sg",
                "target_form_id": "F_L01_CONCEPT_011_nom_sg",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "paradigm_leveling:stem:from_acc_sg:contagion",
            },
            {
                "edge_id": "EDGE_V03_LVL_NO_CONTAGION",
                "branch_id": "N01->L01",
                "event_id": "EVT_V03_CLASS_MIG",
                "tag": "ANALOGY",
                "source_form_id": "F_N01_CONCEPT_012_nom_sg",
                "target_form_id": "F_L01_CONCEPT_012_nom_sg",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "paradigm_leveling:stem:from_nom_sg",
            },
            {
                "edge_id": "EDGE_V03_COLEX",
                "branch_id": "N01->L01",
                "event_id": "EVT_V03_COLEX",
                "tag": "SEM_SHIFT",
                "source_form_id": "F_N01_CONCEPT_015",
                "target_form_id": "F_L01_CONCEPT_015",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "core_colex_shift:from=CONCEPT_014:mode=colexification",
            },
        ]
    )
    events_path.write_text(json.dumps(ev_data, ensure_ascii=False), encoding="utf-8")
    traces_path.write_text(json.dumps(tr_data, ensure_ascii=False), encoding="utf-8")

    # 4. Inject class_id on Tab 3 paradigms
    par_path = bdir / "truth" / "paradigms.json"
    par_data = json.loads(par_path.read_text(encoding="utf-8"))
    for p in par_data["paradigms"]:
        if p["concept_id"] == "CONCEPT_010":
            if p["variety_id"] == "N01":
                p["class_id"] = "cls_archaic"
            elif p["variety_id"] == "L01":
                p["class_id"] = "cls_minor"
            elif p["variety_id"] == "N00":
                p["class_id"] = "cls_major"
            else:
                p.pop("class_id", None)  # verify default fallback -> "default"
    par_path.write_text(json.dumps(par_data, ensure_ascii=False), encoding="utf-8")

    # Extract & verify all v0.3 payload fields
    payload = extract_family_view_payload(bdir)
    nodes = {n["id"]: n for n in payload["tree"]["nodes"]}
    assert nodes["N01"]["geo"]["prestige_score"] == pytest.approx(0.8)
    assert nodes["L01"]["geo"]["prestige_score"] == pytest.approx(-0.35)
    assert nodes["N00"]["stress_system"] == "weight_sensitive"
    assert nodes["N01"]["stress_system"] == "initial"
    assert nodes["N00"]["syllable_grammar"] == {"max_onset": 2, "max_coda": 1, "label": "C(C)VC"}
    assert nodes["L01"]["syllable_grammar"] == {"max_onset": 1, "max_coda": 0, "label": "CV"}
    assert nodes["L01"]["marginal_inventory"] == ["f", "θ"]

    r_areal = next(r for r in payload["branch_rules"]["N00->N01"] if r["rule_id"] == "R_V03_AREAL")
    assert r_areal["areal_source_branch_id"] == "N00->N02"
    assert r_areal["areal_label"] == "Sprachbund ← N00->N02"
    r_link = next(r for r in payload["branch_rules"]["N01->L01"] if r["rule_id"] == "R_V03_LINKAGE")
    assert r_link["linkage_origin_branch_id"] == "N01->L02"
    assert r_link["linkage_label"] == "Linkage ↔ N01->L02"

    # Branch events & Tab 2 steps
    prosody_ev = next(e for e in payload["events"] if e["event_id"] == "EVT_V03_PROSODY")
    assert "stress shift: weight_sensitive → initial" in prosody_ev["summary"]
    assert "syllable drift: max_coda 2 → 0" in prosody_ev["summary"]

    c1_prosody = [s for s in payload["derivation_steps"]["CONCEPT_001"] if s["tag"] == "PROSODY_SHIFT"]
    assert len(c1_prosody) == 1
    assert "stress shift: weight_sensitive → initial" in c1_prosody[0]["summary"]
    assert "syllable drift: max_coda 2 → 0" in c1_prosody[0]["summary"]

    # B8 preview guard: PROSODY_SHIFT + SUB never fabricates intermediate forms
    branch_map = {"N00->N01": {"parent_id": "N00", "child_id": "N01"}}
    forms_b8 = {"N00": [{"form": "pata"}], "N01": [{"form": "bada"}]}
    steps_b8 = [
        {"branch_id": "N00->N01", "tag": "SUB", "affects_citation": True},
        {"branch_id": "N00->N01", "tag": "PROSODY_SHIFT", "affects_citation": True},
    ]
    _attach_branch_form_previews(steps_b8, forms_b8, branch_map)
    assert all("before_form" not in st and "after_form" not in st for st in steps_b8)

    c14_loan = next(s for s in payload["derivation_steps"]["CONCEPT_014"] if s["event_id"] == "EVT_V03_WW_LOAN")
    assert "Wanderwort hop #1" in c14_loan["summary"]
    assert "repaired: 2 epenthesis" in c14_loan["summary"]
    assert "imported /f/" in c14_loan["summary"]
    assert c14_loan["imported_marginal_segments"] == ["f"]

    c7_gram = next(s for s in payload["derivation_steps"]["CONCEPT_007"] if s["event_id"] == "EVT_V03_GRAM_AFFIX")
    assert "grammaticalized < *mens" in c7_gram["summary"]

    c11_steps = [s for s in payload["derivation_steps"]["CONCEPT_011"] if s["event_id"] == "EVT_V03_CLASS_MIG"]
    c11_summary = " ".join(s["summary"] for s in c11_steps)
    assert "class shift: cls_minor → cls_major" in c11_summary
    assert "class contagion" in c11_summary

    c12_steps = [s for s in payload["derivation_steps"]["CONCEPT_012"] if s["event_id"] == "EVT_V03_CLASS_MIG"]
    assert len(c12_steps) == 1
    assert "Analogical leveling (modeled on NOM.SG)" in c12_steps[0]["summary"]
    assert "class contagion" not in c12_steps[0]["summary"].lower()

    c15_colex = next(s for s in payload["derivation_steps"]["CONCEPT_015"] if s["event_id"] == "EVT_V03_COLEX")
    assert "colexified/derived ← CONCEPT_014" in c15_colex["summary"]

    # Tab 3 class_id extraction & default fallback
    c10_nodes = payload["paradigms"]["by_concept"]["CONCEPT_010"]["by_node"]
    assert c10_nodes["N00"]["class_id"] == "cls_major"
    assert c10_nodes["N01"]["class_id"] == "cls_archaic"
    assert c10_nodes["L01"]["class_id"] == "cls_minor"
    assert c10_nodes["N02"]["class_id"] == "default"

    # HTML rendering & XSS checks in JavaScriptCore
    html_text = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)
    assert "PROSODY_SHIFT" in html_text
    assert "Sprachbund ←" in html_text
    assert "Linkage ↔" in html_text

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        evil = "<script>alert('xss_v03')</script>"
        xss_payload = json.loads(json.dumps(payload, ensure_ascii=False))
        for n in xss_payload["tree"]["nodes"]:
            if n["id"] == "N01":
                n["stress_system"] = evil
                n["syllable_grammar"] = {"max_onset": 1, "max_coda": 0, "label": evil}
                n["marginal_inventory"] = [evil]
        xss_payload["branch_rules"]["N00->N01"][0]["areal_source_branch_id"] = evil
        xss_payload["branch_rules"]["N00->N01"][0]["linkage_origin_branch_id"] = evil
        xss_payload["paradigms"]["by_concept"]["CONCEPT_010"]["by_node"]["N01"]["class_id"] = evil
        xss_payload["derivation_steps"]["CONCEPT_014"][0]["wanderwort_chain_id"] = evil
        xss_payload["derivation_steps"]["CONCEPT_014"][0]["imported_marginal_segments"] = [evil]

        app_p = tmp_path / "app_v03.js"
        pay_p = tmp_path / "pay_v03.json"
        xss_p = tmp_path / "xss_v03.json"
        app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
        pay_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        xss_p.write_text(json.dumps(xss_payload, ensure_ascii=False), encoding="utf-8")

        harness = r"""
        const appSrc = read(APP_JS_PATH);
        const fam = JSON.parse(read(PAY_PATH));
        const xssFam = JSON.parse(read(XSS_PATH));
        new Function(appSrc);

        globalThis.window = globalThis;
        globalThis.addEventListener = function() {};
        globalThis.getComputedStyle = function() { return { getPropertyValue() { return '#3b82f6'; } }; };
        globalThis.document = {
          title: 'SynthPhylo v0.3 Audit',
          readyState: 'complete',
          documentElement: { style: { setProperty() {} }, getAttribute() { return 'dark'; } },
          getElementById() { return null; },
          querySelectorAll() { return []; },
          addEventListener() {},
        };
        const exposed = appSrc.replace(
          "  boot();",
          "  globalThis.__SP_V03__ = { state, initFamilyDefaults, renderPhyloTab, renderConceptTab, renderParadigmTab };"
        );
        eval(exposed);
        const app = globalThis.__SP_V03__;

        app.state.families = [fam];
        app.state.familyIdx = 0;
        app.initFamilyDefaults(fam);
        app.state.selectedNodeId = 'N01';
        app.state.selectedBranchId = 'N00->N01';
        const tab1N01 = app.renderPhyloTab(fam);
        for (const marker of ['Prestige: +0.8', 'Syllables: C(C)V', 'Sprachbund ← N00-&gt;N02', 'Prosody / Syllable Shift', 'stress shift: weight_sensitive → initial']) {
          if (!tab1N01.includes(marker)) throw new Error('Missing Tab 1 N01 marker: ' + marker);
        }
        app.state.selectedNodeId = 'L01';
        app.state.selectedBranchId = 'N01->L01';
        const tab1L01 = app.renderPhyloTab(fam);
        for (const marker of ['Prestige: -0.35', 'Syllables: CV', 'Marginal: /f/, /θ/', 'Linkage ↔ N01-&gt;L02', 'Wanderwort hop #1', 'repaired: 2 epenthesis']) {
          if (!tab1L01.includes(marker)) throw new Error('Missing Tab 1 L01 marker: ' + marker);
        }

        app.state.selectedConceptId = 'CONCEPT_001';
        app.state.traceTargetNodeId = 'L01';
        const tab2C1 = app.renderConceptTab(fam);
        if (!tab2C1.includes('Prosody / Syllable Shift')) throw new Error('Missing Tab 2 PROSODY_SHIFT badge');

        app.state.selectedConceptId = 'CONCEPT_014';
        const tab2C14 = app.renderConceptTab(fam);
        for (const marker of ['Wanderwort hop #1', 'repaired: 2 epenthesis', 'Marginal: /f/']) {
          if (!tab2C14.includes(marker)) throw new Error('Missing Tab 2 loan marker: ' + marker);
        }

        app.state.paradigmConceptId = 'CONCEPT_010';
        const tab3 = app.renderParadigmTab(fam);
        for (const marker of ['cls_major', 'cls_archaic', 'cls_minor']) {
          if (!tab3.includes(marker)) throw new Error('Missing Tab 3 class_id pill: ' + marker);
        }

        // XSS audit
        app.state.families = [xssFam];
        app.initFamilyDefaults(xssFam);
        app.state.selectedNodeId = 'N01';
        app.state.selectedBranchId = 'N00->N01';
        app.state.selectedConceptId = 'CONCEPT_014';
        app.state.traceTargetNodeId = 'L01';
        app.state.paradigmConceptId = 'CONCEPT_010';
        const xssHtml = [app.renderPhyloTab(xssFam), app.renderConceptTab(xssFam), app.renderParadigmTab(xssFam)].join('\n');
        if (xssHtml.includes("<script>alert('xss_v03')</script>")) {
          throw new Error('Unescaped v0.3 XSS payload detected');
        }
        if (!xssHtml.includes('&lt;script&gt;alert(&#39;xss_v03&#39;)&lt;/script&gt;')) {
          throw new Error('Expected escaped XSS string missing');
        }
        print('OK_V03_RENDER_XSS');
        """
        script = (
            f"const APP_JS_PATH = {str(app_p)!r};\n"
            f"const PAY_PATH = {str(pay_p)!r};\n"
            f"const XSS_PATH = {str(xss_p)!r};\n"
            + harness
        )
        res = subprocess.run([str(jsc), "-e", script], capture_output=True, text=True)
        assert res.returncode == 0, f"JSC v0.3 audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_V03_RENDER_XSS" in res.stdout


def test_v04_paradigm_evolution_extraction_rendering_12_cells_and_hygiene(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify v0.4 CELL_GAIN/CELL_LOSS/CLASS_SPLIT badges, 12-cell canonical headers, per-variety cell counts/deltas, selector span text, and dual-mode token hygiene."""
    import shutil
    from conlang_cognate_generation.viz.html_renderer import _APP_SCRIPT_JS

    bdir = tmp_path / "v04_bundle"
    shutil.copytree(golden_bundle_dir, bdir)

    # 1. Patch truth/paradigms.json:
    #    - CONCEPT_010 (NOUN): N00=4 cells, L01=12 cells (shuffled!), L02=4 cells (cls_minor), L03=3 cells (-1)
    #    - CONCEPT_013 (VERB): N00=4 cells, L01=12 verb cells (shuffled!)
    par_path = bdir / "truth" / "paradigms.json"
    par_data = json.loads(par_path.read_text(encoding="utf-8"))

    def _clone_cell(base_cell: dict[str, Any], cell_id: str, feats: list[str], suffix_tok: str) -> dict[str, Any]:
        c = json.loads(json.dumps(base_cell))
        c["cell_id"] = cell_id
        c["features"] = feats
        c["is_citation"] = False
        c["form"]["form_id"] = f"{base_cell['form']['form_id']}_{cell_id}"
        c["form"]["cell_id"] = cell_id
        if suffix_tok:
            root_mid = c["form"]["morphs"][0]["morph_id"]
            aff_mid = f"M_{cell_id}_aff"
            c["form"]["morphs"] = [
                c["form"]["morphs"][0],
                {"morph_id": aff_mid, "etymon_id": f"ETY_AFFIX_{cell_id}", "role": "suffix"},
            ]
            base_root_slots = [s for s in c["form"]["slots"] if s["morph_id"] == root_mid]
            c["form"]["slots"] = base_root_slots + [
                {
                    "slot_id": f"S_{cell_id}_aff_0",
                    "symbol": suffix_tok,
                    "morph_id": aff_mid,
                    "origin_etymon_id": f"ETY_AFFIX_{cell_id}",
                }
            ]
            c["form"]["boundaries"] = [
                {
                    "boundary_id": f"B_{cell_id}_0",
                    "symbol": "-",
                    "after_slot_index": len(base_root_slots) - 1,
                    "left_morph_id": root_mid,
                    "right_morph_id": aff_mid,
                }
            ]
            c["form"]["syllables"] = []
        return c

    extra_noun_specs = [
        ("obl_du", ["OBL", "DU"], "u"),
        ("nom_du", ["NOM", "DU"], "o"),
        ("loc_pl", ["LOC", "PL"], "i"),
        ("ins_sg", ["INS", "SG"], "e"),
        ("gen_pl", ["GEN", "PL"], "a"),
        ("dat_sg", ["DAT", "SG"], "u"),
        ("obl_pl", ["OBL", "PL"], "o"),
        ("nom_pl", ["NOM", "PL"], "i"),
    ]
    sample_c10_nom: dict[str, Any] | None = None
    for p in par_data["paradigms"]:
        if p["concept_id"] == "CONCEPT_010":
            if p["variety_id"] == "N00":
                p["class_id"] = "cls_major"
                sample_c10_nom = next(c for c in p["cells"] if c["cell_id"] == "nom_sg")
            elif p["variety_id"] == "L01":
                p["class_id"] = "cls_major"
                base_nom = next(c for c in p["cells"] if c["cell_id"] == "nom_sg")
                added = [_clone_cell(base_nom, cid_n, fts, suf) for cid_n, fts, suf in extra_noun_specs]
                # Deliberately prepend reversed extra cells to verify canonical sorting
                p["cells"] = added + list(p["cells"])
            elif p["variety_id"] == "L02":
                p["class_id"] = "cls_minor"
            elif p["variety_id"] == "L03":
                p["class_id"] = "cls_major"
                p["cells"] = [c for c in p["cells"] if c["cell_id"] != "loc_sg"]

    assert sample_c10_nom is not None
    verb_12_specs = [
        ("fut_pl", ["FUT", "PL"], "u"),
        ("fut_3sg", ["FUT", "3SG"], "o"),
        ("pst_pl", ["PST", "PL"], "i"),
        ("pst_1sg", ["PST", "1SG"], "e"),
        ("prs_pl", ["PRS", "PL"], "a"),
        ("prs_2sg", ["PRS", "2SG"], "u"),
        ("ptcp", ["PTCP"], "o"),
        ("imp_2sg", ["IMP", "2SG"], "i"),
        ("pfv", ["PFV"], "e"),
        ("pst_3sg", ["PST", "3SG"], "a"),
        ("prs_1sg", ["PRS", "1SG"], "u"),
    ]
    verb_base = json.loads(json.dumps(sample_c10_nom))
    verb_base["cell_id"] = "prs_3sg"
    verb_base["features"] = ["PRS", "3SG"]
    verb_base["is_citation"] = True
    verb_base["form"]["concept_id"] = "CONCEPT_013"
    verb_base["form"]["cell_id"] = "prs_3sg"

    v_n00_base = json.loads(json.dumps(verb_base))
    v_n00_base["form"]["variety_id"] = "N00"
    v_n00_base["form"]["form_id"] = "F_N00_CONCEPT_013_prs_3sg"
    v_l01_base = json.loads(json.dumps(verb_base))
    v_l01_base["form"]["variety_id"] = "L01"
    v_l01_base["form"]["form_id"] = "F_L01_CONCEPT_013_prs_3sg"

    par_data["paradigms"].extend(
        [
            {
                "paradigm_id": "PAR_N00_CONCEPT_013",
                "variety_id": "N00",
                "concept_id": "CONCEPT_013",
                "pos": "verb",
                "class_id": "cls_major",
                "stem_etymon_id": v_n00_base["form"]["etymon_id"],
                "citation_cell_id": "prs_3sg",
                "cells": [
                    v_n00_base,
                    _clone_cell(v_n00_base, "prs_1sg", ["PRS", "1SG"], "u"),
                    _clone_cell(v_n00_base, "pst_3sg", ["PST", "3SG"], "a"),
                    _clone_cell(v_n00_base, "pfv", ["PFV"], "e"),
                ],
            },
            {
                "paradigm_id": "PAR_L01_CONCEPT_013",
                "variety_id": "L01",
                "concept_id": "CONCEPT_013",
                "pos": "verb",
                "class_id": "cls_major",
                "stem_etymon_id": v_l01_base["form"]["etymon_id"],
                "citation_cell_id": "prs_3sg",
                "cells": [
                    *(_clone_cell(v_l01_base, cid_v, fts, suf) for cid_v, fts, suf in verb_12_specs),
                    v_l01_base,
                ],
            },
        ]
    )
    par_path.write_text(json.dumps(par_data, ensure_ascii=False), encoding="utf-8")

    # 2. Inject v0.4 morphology events & derivation edges
    events_path = bdir / "truth" / "events.json"
    traces_path = bdir / "truth" / "derivation_traces.json"
    ev_data = json.loads(events_path.read_text(encoding="utf-8"))
    tr_data = json.loads(traces_path.read_text(encoding="utf-8"))

    ev_data["events"].extend(
        [
            {
                "event_id": "EVT_V04_GAIN",
                "branch_id": "N01->L01",
                "step_order": 97,
                "time_from_root_ky": 1.6,
                "event_kind": "morphology",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_L01_CONCEPT_010_nom_du"],
                "details": {
                    "operation": "paradigm_feature_gain",
                    "pos": "noun",
                    "feature_axis": "number",
                    "new_value": "sg_du_pl",
                    "added_cells": "nom_pl,obl_pl,dat_sg,gen_pl,ins_sg,loc_pl,nom_du,obl_du",
                    "cells_before": 4,
                    "cells_after": 12,
                    "e_score": 1.667,
                    "i_score": 0.22,
                    "grammaticalized": True,
                    "grammaticalized_from_etymon_id": "ETY_DUAL_SRC",
                    "grammaticalized_from_concept_id": "CONCEPT_002",
                    "grammaticalized_source_form": "dwo",
                },
            },
            {
                "event_id": "EVT_V04_LOSS",
                "branch_id": "N02->L03",
                "step_order": 98,
                "time_from_root_ky": 1.7,
                "event_kind": "morphology",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_L03_CONCEPT_010_nom_sg"],
                "details": {
                    "operation": "paradigm_feature_loss",
                    "pos": "noun",
                    "feature_axis": "peripheral_case",
                    "new_value": "gen",
                    "removed_cells": "loc_sg",
                    "cells_before": 4,
                    "cells_after": 3,
                    "e_score": 0.167,
                    "i_score": 0.35,
                    "homophonous_triggered": True,
                },
            },
            {
                "event_id": "EVT_V04_SPLIT",
                "branch_id": "N01->L02",
                "step_order": 99,
                "time_from_root_ky": 1.8,
                "event_kind": "morphology",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_L02_CONCEPT_010_nom_sg"],
                "details": {
                    "operation": "paradigm_class_split",
                    "pos": "noun",
                    "new_class_id": "cls_minor",
                    "condition": "vowel_final",
                    "cells_after": 4,
                    "e_score": 0.333,
                    "i_score": 0.42,
                },
            },
            {
                "event_id": "EVT_V04_ANALOGY_PRESSURE",
                "branch_id": "N01->L01",
                "step_order": 100,
                "time_from_root_ky": 2.0,
                "event_kind": "morphology",
                "affected_concept_ids": ["CONCEPT_010"],
                "affected_form_ids": ["F_L01_CONCEPT_010_nom_sg"],
                "details": {
                    "operation": "analogical_leveling",
                    "cell_pressure_multiplier": 2.65,
                    "leveled_concept_count": 1,
                },
            },
        ]
    )
    tr_data["edges"].extend(
        [
            {
                "edge_id": "EDGE_V04_GAIN",
                "branch_id": "N01->L01",
                "event_id": "EVT_V04_GAIN",
                "tag": "AFFIX",
                "source_form_id": "F_N01_CONCEPT_010_nom_sg",
                "target_form_id": "F_L01_CONCEPT_010_nom_du",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "paradigm_feature_gain:number:sg_du_pl:nom_du:ETY_DUAL_SRC",
            },
            {
                "edge_id": "EDGE_V04_SPLIT",
                "branch_id": "N01->L02",
                "event_id": "EVT_V04_SPLIT",
                "tag": "ANALOGY",
                "source_form_id": "F_N01_CONCEPT_010_nom_sg",
                "target_form_id": "F_L02_CONCEPT_010_nom_sg",
                "source_slot_ids": ["S1"],
                "target_slot_ids": ["S2"],
                "note": "paradigm_class_split:noun:cls_major->cls_minor:vowel_final",
            },
        ]
    )
    events_path.write_text(json.dumps(ev_data, ensure_ascii=False), encoding="utf-8")
    traces_path.write_text(json.dumps(tr_data, ensure_ascii=False), encoding="utf-8")

    # 3. Extract payload and verify all v0.4 structured fields
    payload = extract_family_view_payload(bdir)
    summary = payload["summary"]
    assert summary["paradigm_cell_min"] == 3
    assert summary["paradigm_cell_max"] == 12
    assert summary["paradigm_feature_gains"] >= 1
    assert summary["paradigm_feature_losses"] >= 1
    assert summary["paradigm_class_splits"] >= 1

    branches = {b["id"]: b for b in payload["tree"]["branches"]}
    assert branches["N01->L01"]["paradigm_feature_gains"] >= 1
    assert branches["N02->L03"]["paradigm_feature_losses"] >= 1
    assert branches["N01->L02"]["paradigm_class_splits"] >= 1

    c10_tags = {s["tag"] for s in payload["derivation_steps"]["CONCEPT_010"]}
    assert {"CELL_GAIN", "CELL_LOSS", "CLASS_SPLIT"} <= c10_tags
    assert any(
        s.get("grammaticalized_from") == "*dwo"
        for s in payload["derivation_steps"]["CONCEPT_010"]
        if s["tag"] == "CELL_GAIN"
    )

    c10_par = payload["paradigms"]["by_concept"]["CONCEPT_010"]
    assert c10_par["cells_order"] == [
        "nom_sg",
        "acc_sg",
        "gen_sg",
        "loc_sg",
        "dat_sg",
        "ins_sg",
        "nom_pl",
        "obl_pl",
        "gen_pl",
        "loc_pl",
        "nom_du",
        "obl_du",
    ]
    assert c10_par["cell_count_min"] == 3
    assert c10_par["cell_count_max"] == 12
    assert c10_par["by_node"]["L01"]["num_cells"] == 12
    assert c10_par["by_node"]["L01"]["cell_delta"] == 8
    assert "CELL_GAIN" in c10_par["by_node"]["L01"]["badges"]
    assert c10_par["by_node"]["L03"]["num_cells"] == 3
    assert c10_par["by_node"]["L03"]["cell_delta"] == -1
    assert "CELL_LOSS" in c10_par["by_node"]["L03"]["badges"]
    assert "CLASS_SPLIT" in c10_par["by_node"]["L02"]["badges"]

    c13_par = payload["paradigms"]["by_concept"]["CONCEPT_013"]
    assert c13_par["cells_order"] == [
        "prs_3sg",
        "prs_1sg",
        "prs_2sg",
        "prs_pl",
        "pst_3sg",
        "pst_1sg",
        "pst_pl",
        "fut_3sg",
        "fut_pl",
        "pfv",
        "imp_2sg",
        "ptcp",
    ]
    assert c13_par["cell_count_min"] == 4
    assert c13_par["cell_count_max"] == 12

    # 4. Render HTML in both standalone & Antigravity UI modes and verify token hygiene
    standalone_html = render_family_inspector_html(payload, antigravity_ui=False)
    ag_html = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(standalone_html)
    _assert_antigravity_token_hygiene(ag_html)
    assert "applyStandaloneThemeFallback" in standalone_html
    assert "applyStandaloneThemeFallback" not in ag_html
    for marker in ("CELL_GAIN", "CELL_LOSS", "CLASS_SPLIT", "DAT.SG", "NOM.DU", "FUT.3SG", "cells across tree"):
        assert marker in standalone_html
        assert marker in ag_html

    # 5. Headless JavaScriptCore render check for Tab 1, Tab 2 & Tab 3 (12 noun + 12 verb headers, badges, deltas & selector)
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        app_p = tmp_path / "app_v04.js"
        pay_p = tmp_path / "pay_v04.json"
        app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
        pay_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        harness = r"""
        const appSrc = read(APP_JS_PATH);
        const fam = JSON.parse(read(PAY_PATH));
        new Function(appSrc);

        globalThis.window = globalThis;
        globalThis.addEventListener = function() {};
        globalThis.getComputedStyle = function() { return { getPropertyValue() { return '#3b82f6'; } }; };
        globalThis.document = {
          title: 'SynthPhylo v0.4 Audit',
          readyState: 'complete',
          documentElement: { style: { setProperty() {} }, getAttribute() { return 'dark'; } },
          getElementById() { return null; },
          querySelectorAll() { return []; },
          addEventListener() {},
        };
        const exposed = appSrc.replace(
          "  boot();",
          "  globalThis.__SP_V04__ = { state, initFamilyDefaults, renderPhyloTab, renderConceptTab, renderParadigmTab };"
        );
        eval(exposed);
        const app = globalThis.__SP_V04__;

        app.state.families = [fam];
        app.state.familyIdx = 0;
        app.initFamilyDefaults(fam);

        // Tab 1: branch events + cell pressure pill
        app.state.selectedNodeId = 'L01';
        app.state.selectedBranchId = 'N01->L01';
        const tab1L01 = app.renderPhyloTab(fam);
        for (const m of ['+CELL', 'cell pressure ×2.65']) {
          if (!tab1L01.includes(m)) throw new Error('Missing Tab 1 L01 v0.4 marker: ' + m);
        }
        app.state.selectedNodeId = 'L03';
        app.state.selectedBranchId = 'N02->L03';
        const tab1L03 = app.renderPhyloTab(fam);
        if (!tab1L03.includes('−CELL')) throw new Error('Missing Tab 1 L03 −CELL badge');

        app.state.selectedNodeId = 'L02';
        app.state.selectedBranchId = 'N01->L02';
        const tab1L02 = app.renderPhyloTab(fam);
        if (!tab1L02.includes('Class Split')) throw new Error('Missing Tab 1 L02 Class Split badge');

        // Tab 2: Derivation trace badges
        app.state.selectedConceptId = 'CONCEPT_010';
        app.state.traceTargetNodeId = 'L01';
        const tab2L01 = app.renderConceptTab(fam);
        if (!tab2L01.includes('+CELL')) throw new Error('Missing Tab 2 CELL_GAIN badge');
        app.state.traceTargetNodeId = 'L03';
        const tab2L03 = app.renderConceptTab(fam);
        if (!tab2L03.includes('−CELL')) throw new Error('Missing Tab 2 CELL_LOSS badge');
        app.state.traceTargetNodeId = 'L02';
        const tab2L02 = app.renderConceptTab(fam);
        if (!tab2L02.includes('Class Split')) throw new Error('Missing Tab 2 CLASS_SPLIT badge');

        // Tab 3 (NOUN 12-cell): headers, per-variety counts/deltas, badges & selector span text
        app.state.paradigmConceptId = 'CONCEPT_010';
        const tab3Noun = app.renderParadigmTab(fam);
        for (const m of [
          '3–12 cells across tree',
          '12 cells (+8)',
          '3 cells (−1)',
          '+CELL',
          '−CELL',
          'Class Split',
          'DAT.SG',
          'INS.SG',
          'GEN.PL',
          'LOC.PL',
          'NOM.DU',
          'OBL.DU',
        ]) {
          if (!tab3Noun.includes(m)) throw new Error('Missing Tab 3 NOUN v0.4 marker: ' + m);
        }

        // Tab 3 (VERB 12-cell): canonical verb headers & selector span text
        app.state.paradigmConceptId = 'CONCEPT_013';
        const tab3Verb = app.renderParadigmTab(fam);
        for (const m of [
          '4–12 cells across tree',
          'PRS.2SG',
          'PRS.PL',
          'PST.1SG',
          'PST.PL',
          'FUT.3SG',
          'FUT.PL',
        ]) {
          if (!tab3Verb.includes(m)) throw new Error('Missing Tab 3 VERB v0.4 marker: ' + m);
        }
        print('OK_V04_VIZ_RENDER');
        """
        script = (
            f"const APP_JS_PATH = {str(app_p)!r};\n"
            f"const PAY_PATH = {str(pay_p)!r};\n"
            + harness
        )
        res = subprocess.run([str(jsc), "-e", script], capture_output=True, text=True)
        assert res.returncode == 0, f"JSC v0.4 audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_V04_VIZ_RENDER" in res.stdout


# ---------------------------------------------------------------------------
# 9. Blind-Leaf Bundle & Side-by-Side Comparative Reconstruction Inspector
# ---------------------------------------------------------------------------


def _build_blind_bundle(tmp_path: Path, *, family_id: str = "SYNTH_BLIND_TEST", seed: int = 77, num_leaves: int = 4) -> Path:
    base = SimulationConfig.from_preset(PresetName.STANDARD.value)
    cfg = base.model_copy(
        update={
            "family_id": family_id,
            "seed": seed,
            "tree": base.tree.model_copy(update={"num_leaves": num_leaves}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 12}),
            "emit_workbench_payload": False,
        }
    )
    bundle = simulate_family(cfg)
    exported = export_simulation_bundle(
        bundle,
        tmp_path,
        emit_workbench_payload=False,
        export_paradigms=False,
        export_schemas=False,
        blind_leaf_bundle=True,
    )
    return exported.bundle_root


def _make_synthetic_submission(
    bundle_dir: Path,
    run_dir: Path,
    *,
    dataset_id: str | None = None,
    include_eval_report: bool = True,
    include_telemetry: bool = True,
    include_r07: bool = True,
    unmatched_split: bool = False,
) -> Path:
    """Create a realistic synthetic solver submission directory aligned to a blind bundle."""
    run_dir.mkdir(parents=True, exist_ok=True)
    fam = extract_family_view_payload(bundle_dir)
    ds_id = dataset_id if dataset_id is not None else fam["family_id"]
    true_to_blind = fam.get("true_to_blind_leaf_map") or {
        n["id"]: n["id"] for n in fam["tree"]["nodes"] if n["is_leaf"]
    }
    blind_to_true = {v: k for k, v in true_to_blind.items()}
    root_id = fam["tree"]["root_id"]
    true_nodes = {n["id"]: n for n in fam["tree"]["nodes"]}
    true_internals = [n["id"] for n in fam["tree"]["nodes"] if not n["is_leaf"]]
    non_root_internal = next((nid for nid in true_internals if nid != root_id), None)

    def _to_blind_newick(nid: str, rename_internal: dict[str, str]) -> str:
        node = true_nodes[nid]
        if node["is_leaf"]:
            return true_to_blind.get(nid, nid)
        kids = ",".join(_to_blind_newick(cid, rename_internal) for cid in node["children"])
        lbl = rename_internal.get(nid, nid)
        return f"({kids}){lbl}"

    rename_map: dict[str, str] = {root_id: "Root"}
    if non_root_internal:
        rename_map[non_root_internal] = "Proto_CladeA"
    if unmatched_split:
        blind_leaves = sorted(blind_to_true.keys())
        # Deliberately build a mismatched clade + polytomy over blind leaves
        if len(blind_leaves) >= 4:
            inferred_newick = f"({blind_leaves[0]},({blind_leaves[1]},({blind_leaves[2]},{blind_leaves[3]})Proto_Fake)Proto_Outer)Root;"
        else:
            inferred_newick = f"({','.join(blind_leaves)})Root;"
    else:
        inferred_newick = _to_blind_newick(root_id, rename_map) + ";"

    concepts = [c["id"] for c in fam["concepts"]]
    root_protos: dict[str, list[str]] = {}
    clade_protos: dict[str, list[str]] = {}
    fwd_preds: dict[str, dict[str, list[str]]] = {bl: {} for bl in blind_to_true}
    cognate_clusters: dict[str, list[str]] = {}

    for idx, cid in enumerate(concepts):
        root_flist = fam["forms"][cid].get(root_id) or []
        true_toks = list(root_flist[0]["tokens"]) if root_flist else ["p", "a"]
        if idx == 0:
            # Exact match
            root_protos[cid] = list(true_toks)
        elif idx == 1:
            # Near match (1 minor voicing/length change)
            mut = list(true_toks)
            mut[0] = "b" if mut[0] == "p" else ("p" if mut[0] == "b" else (mut[0] + "ː" if not mut[0].endswith("ː") else mut[0][:-1]))
            root_protos[cid] = mut
        elif idx == 2:
            # Clear mismatch
            root_protos[cid] = ["k", "u", "m", "o", "r", "a"]
        # idx == 3 left unreconstructed on Root
        elif idx > 3:
            root_protos[cid] = list(true_toks)

        if non_root_internal and not unmatched_split:
            sub_flist = fam["forms"][cid].get(non_root_internal) or []
            if sub_flist and idx != 3:
                clade_protos[cid] = list(sub_flist[0]["tokens"])

        cg_forms: list[str] = []
        for bl, tl in sorted(blind_to_true.items()):
            lf_list = fam["forms"][cid].get(tl) or []
            if lf_list:
                cg_forms.append(lf_list[0]["form_id"])
                fwd_preds[bl][cid] = list(lf_list[0]["tokens"]) if idx % 3 != 2 else ["z", "i"]
        cognate_clusters[f"cg{idx + 1}"] = cg_forms

    first_blind = sorted(blind_to_true.keys())[0]
    second_blind = sorted(blind_to_true.keys())[1]
    first_leaf_form_id = (fam["forms"][concepts[0]].get(blind_to_true[first_blind]) or [{}])[0].get(
        "form_id", f"F_{first_blind}_{concepts[0]}_01"
    )
    second_leaf_form_id = (fam["forms"][concepts[1]].get(blind_to_true[second_blind]) or [{}])[0].get(
        "form_id", f"F_{second_blind}_{concepts[1]}_01"
    )

    sample_parent = "Root"
    sample_child = "Proto_CladeA" if (non_root_internal and not unmatched_split) else first_blind
    first_gt_branch = fam["tree"]["branches"][0]["id"]
    first_gt_rule = (fam["branch_rules"].get(first_gt_branch) or [None])[0]

    submission_obj: dict[str, Any] = {
        "schema_version": "synthphylo-submission-v1",
        "dataset_id": ds_id,
        "inferred_newick": inferred_newick,
        "root_ambiguity_declared": False,
        "branch_rules": [
            {
                "rule_id": "r1",
                "parent_id": sample_parent,
                "child_id": sample_child,
                "step_order": 0,
                "operation": "substitute",
                "dsl": "p > b / V _ V",
                "target_symbols": ["p"],
                "output_symbols": ["b"],
                "affected_form_changes": [
                    {
                        "concept_id": concepts[0],
                        "before_tokens": ["a", "p", "a"],
                        "after_tokens": ["a", "b", "a"],
                        "source_segment": "p",
                        "target_segment": "b",
                    }
                ],
                "referenced_class_ids": [],
                "natural_class_members": [],
            }
        ],
        "node_proto_forms": {
            "Root": root_protos,
            **({"Proto_CladeA": clade_protos} if clade_protos else {}),
            **({"Proto_Fake": {concepts[0]: ["t", "a"]}} if unmatched_split else {}),
        },
        "node_proto_candidates": {
            "Root": {concepts[0]: [root_protos[concepts[0]], ["p", "o"]]},
        },
        "forward_leaf_predictions": fwd_preds,
        "borrowings": [
            {
                "form_id": first_leaf_form_id,
                "status": "borrowed",
                "donor": second_blind,
                "after_rule": "r1",
                "before_rule": None,
                "stratum_label": None,
            },
            {
                "form_id": second_leaf_form_id,
                "status": "suspect",
                "donor": "EXT_SUBSTRATE",
                "after_rule": None,
                "before_rule": None,
                "stratum_label": None,
            },
        ],
        "cognate_clusters": cognate_clusters,
        "span_cognate_clusters": {},
        "morpheme_boundaries": {first_leaf_form_id: [2]},
        "semantic_shifts": [
            {
                "source_concept_id": concepts[0],
                "target_concept_id": concepts[1],
                "linked_form_ids": [first_leaf_form_id, second_leaf_form_id],
                "root_concept_candidates": [concepts[0], concepts[1]],
                "preferred_root_concept_id": concepts[0],
            }
        ],
        "orthography_emendations": [],
        "promoted_proto_revisions": [],
        "include_paradigms": False,
    }
    (run_dir / "synthphylo_submission.json").write_text(
        json.dumps(submission_obj, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if include_telemetry:
        (run_dir / "run_summary.json").write_text(
            json.dumps(
                {
                    "mode": "blind-workspace",
                    "run_id": f"run-test-{run_dir.name}",
                    "dataset_id": ds_id,
                    "final_rev": 19,
                    "turn_count": 42,
                    "tool_call_count": 77,
                    "finalized": True,
                    "compaction": {
                        "soft_compaction_count": 1,
                        "prespill_compaction_count": 2,
                        "emergency_compaction_count": 0,
                        "voluntary_compaction_count": 0,
                        "deterministic_emergency_trim_count": 0,
                        "tokens_reclaimed_total": 123456,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if include_r07:
        (run_dir / "substance_v2_audit.json").write_text(
            json.dumps(
                {
                    "evaluator_version": "r07-critic-v2",
                    "dataset_id": ds_id,
                    "rev": 19,
                    "checks_executed": ["forward_cascade_residual_mismatch", "chronology_ordering_inconsistency"],
                    "findings": [
                        {
                            "check_kind": "forward_cascade_residual_mismatch",
                            "severity": "advisory",
                            "edge_key": f"{sample_parent}->{sample_child}",
                            "subject_id": f"{sample_parent}->{sample_child}",
                            "summary": f"Branch {sample_parent}->{sample_child} shows residual mismatch (2/10; exact_match_rate=0.800).",
                            "evidence": {
                                "evaluated_concept_count": 10,
                                "residual_count": 2,
                                "exact_match_rate": 0.8,
                            },
                            "remediation": "Inspect branch rules.",
                        }
                    ],
                    "blocking_count": 0,
                    "advisory_count": 1,
                    "counts_by_check": {"forward_cascade_residual_mismatch": 1},
                    "passed": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if include_eval_report:
        matched_map = dict(blind_to_true)
        matched_map["Root"] = root_id
        if non_root_internal and not unmatched_split:
            matched_map["Proto_CladeA"] = non_root_internal
        item_scores: dict[str, Any] = {}
        for idx, cid in enumerate(concepts):
            item_scores[f"{root_id}:{cid}"] = {
                "concept_id": cid,
                "true_node_id": root_id,
                "exact": idx == 0 or idx > 3,
                "suprasegmental_stripped_exact": idx == 0 or idx > 3,
                "feature_ned": 0.0 if (idx == 0 or idx > 3) else (0.04 if idx == 1 else (0.45 if idx == 2 else 1.0)),
                "token_ned": 0.0 if (idx == 0 or idx > 3) else (0.33 if idx == 1 else (0.8 if idx == 2 else 1.0)),
                "target_validity": "validated_target" if idx % 2 == 0 else "underdetermined",
            }
        matched_rules_list = []
        if first_gt_rule:
            matched_rules_list.append(
                {
                    "inferred_branch": f"{sample_parent}->{sample_child}",
                    "inferred_order": 0,
                    "inferred_rule_id": "r1",
                    "true_branch": first_gt_branch,
                    "true_rule_id": first_gt_rule["rule_id"],
                    "true_order": first_gt_rule["step_order"],
                    "true_operation": "substitute",
                    "similarity": 0.92,
                    "natural_class_f1": 0.5,
                }
            )
        eval_obj = {
            "benchmark": str(bundle_dir),
            "report": {
                "schema_version": "synthphylo-eval-v2",
                "dataset_id": ds_id,
                "family_id": fam["family_id"],
                "regime": "blind_observed__subtree_only",
                "view": "raw_tokens",
                "phylogeny": {
                    "matched_node_map": matched_map,
                    "compressed_branch_paths": {f"{sample_parent}->{sample_child}": [first_gt_branch]},
                    "unrooted_splits": {"f1": 1.0 if not unmatched_split else 0.5, "precision": 1.0, "recall": 1.0, "true_positives": 1, "false_positives": 0, "false_negatives": 0},
                    "rooted_splits": {"f1": 1.0 if not unmatched_split else 0.33, "precision": 1.0, "recall": 1.0, "true_positives": 1, "false_positives": 0, "false_negatives": 0},
                    "quartets": {"f1": 1.0, "precision": 1.0, "recall": 1.0, "true_positives": 1, "false_positives": 0, "false_negatives": 0},
                    "generalized_rf_cid": 0.0 if not unmatched_split else 0.4,
                    "generalized_rf_similarity": 1.0 if not unmatched_split else 0.6,
                    "classic_normalized_rf": 0.0 if not unmatched_split else 0.5,
                    "root_exact": not unmatched_split,
                    "root_distance_edges": 0 if not unmatched_split else 1,
                    "matched_internal_node_count": 2 if not unmatched_split else 1,
                    "total_true_internal_node_count": len(true_internals),
                    "clade_matched_node_coverage": 1.0 if not unmatched_split else 0.5,
                },
                "proto_reconstruction": {
                    "overall": {
                        "count": len(concepts),
                        "evaluated_count": len(concepts) - 1,
                        "raw_exact_rate": 0.75,
                        "raw_mean_feature_ned": 0.12,
                        "raw_mean_token_ned": 0.21,
                        "raw_relabel_invariant_corpus_bcubed_f1": 0.84,
                    },
                    "root_only": {
                        "count": len(concepts),
                        "evaluated_count": len(concepts) - 1,
                        "raw_exact_rate": 0.75,
                        "raw_mean_feature_ned": 0.12,
                        "raw_mean_token_ned": 0.21,
                        "raw_relabel_invariant_corpus_bcubed_f1": 0.84,
                    },
                    "by_target_validity": {
                        "validated_target": {
                            "count": 6,
                            "evaluated_count": 6,
                            "raw_exact_rate": 0.8333,
                            "raw_mean_feature_ned": 0.06,
                            "raw_mean_token_ned": 0.11,
                            "raw_relabel_invariant_corpus_bcubed_f1": 0.91,
                        },
                        "underdetermined": {
                            "count": 6,
                            "evaluated_count": 5,
                            "raw_exact_rate": 0.6667,
                            "raw_mean_feature_ned": 0.18,
                            "raw_mean_token_ned": 0.31,
                            "raw_relabel_invariant_corpus_bcubed_f1": 0.77,
                        },
                    },
                    "by_node": {},
                    "item_scores": item_scores,
                },
                "rules_chronology": {
                    "rule_extension_overall": {"f1": 0.25, "true_positives": 1, "false_positives": 0, "false_negatives": 6},
                    "forward_leaf_exact_rate": 0.71,
                    "forward_leaf_feature_ned": 0.08,
                    "forward_leaf_token_ned": 0.15,
                    "relative_order_kendall_tau_b": 1.0,
                    "relative_order_precedence_accuracy": 1.0,
                    "natural_class_generalization_f1": 0.5,
                    "matched_rules": matched_rules_list,
                },
                "cognacy_morphology_orthography": {
                    "form_cognacy_bcubed": {"f1": 0.91, "precision": 0.93, "recall": 0.89},
                    "span_cognacy_bcubed": {"f1": 0.86, "precision": 0.88, "recall": 0.84},
                    "morpheme_boundary_overall": {"f1": 0.8, "precision": 1.0, "recall": 0.67},
                    "morpheme_boundary_explicit": {"f1": 1.0, "precision": 1.0, "recall": 1.0},
                    "morpheme_boundary_fused": {"f1": 0.0, "precision": 1.0, "recall": 0.0},
                    "cross_concept_shift": {"f1": 0.5, "true_positives": 1, "false_positives": 0, "false_negatives": 2},
                    "root_concept_candidate_recall": 1.0,
                    "orthography_false_emendation_rate": 0.0,
                    "typo_recovery": {"f1": 0.0},
                },
                "borrowing": {
                    "loan_detection": {"f1": 0.0, "precision": 0.0, "recall": 0.0, "true_positives": 0, "false_positives": 1, "false_negatives": 2},
                    "stratum_recall": {"early_cryptic": 0.0},
                },
            },
        }
        (run_dir / "eval_report.json").write_text(json.dumps(eval_obj, indent=2), encoding="utf-8")

    return run_dir


def test_blind_leaf_bundle_extraction_and_all_tabs(tmp_path: Path) -> None:
    """extract_family_view_payload auto-detects --blind-leaf-bundle and maps shuffled leaf IDs faithfully."""
    bdir = _build_blind_bundle(tmp_path, family_id="SYNTH_BLIND_A", seed=71, num_leaves=4)
    assert (bdir / "solver_input" / "cldf" / "forms.csv").is_file()
    assert (bdir / "truth" / "cldf_truth" / "cognates.csv").is_file()
    assert not (bdir / "cldf").exists()

    payload = extract_family_view_payload(bdir)
    assert payload["family_id"] == "SYNTH_BLIND_A"
    assert payload["is_blind_leaf_bundle"] is True
    assert payload["summary"]["num_leaves"] == 4
    assert payload["summary"]["num_concepts"] == 12
    assert payload["summary"]["num_forms"] >= 48
    assert payload["summary"]["validated_target_rate"] is not None
    assert len(payload["phoneme_classes"]) > 0
    assert len(payload["blind_leaf_id_map"]) == 4
    assert len(payload["true_to_blind_leaf_map"]) == 4

    # Leaf forms attach to TRUE tree leaf IDs and preserve blind_node_id
    leaf_nodes = [n for n in payload["tree"]["nodes"] if n["is_leaf"]]
    assert all(n.get("blind_id") in payload["blind_leaf_id_map"] for n in leaf_nodes)
    c0_forms = payload["forms"][payload["concepts"][0]["id"]]
    for ln in leaf_nodes:
        assert ln["id"] in c0_forms
        assert c0_forms[ln["id"]][0]["blind_node_id"] == ln["blind_id"]
        assert c0_forms[ln["id"]][0]["etymon_id"]

    # Without submissions, no reconstructions field is attached and HTML renders cleanly
    assert "reconstructions" not in payload
    html_text = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)
    assert _extract_embedded_html_payload(html_text)["families"][0]["is_blind_leaf_bundle"] is True


def test_reconstruction_submission_with_and_without_eval_report(tmp_path: Path) -> None:
    """Verify submission extraction works both WITH eval_report.json and WITHOUT it (pure-Python clade/NED fallback)."""
    bdir = _build_blind_bundle(tmp_path, family_id="SYNTH_BLIND_B", seed=73, num_leaves=4)
    run_full = _make_synthetic_submission(
        bdir,
        tmp_path / "run_full",
        include_eval_report=True,
        include_telemetry=True,
        include_r07=True,
        unmatched_split=False,
    )
    run_bare = _make_synthetic_submission(
        bdir,
        tmp_path / "run_bare",
        include_eval_report=False,
        include_telemetry=False,
        include_r07=False,
        unmatched_split=True,
    )

    # Full run with eval_report + telemetry + R07
    fam_full = extract_family_view_payload(bdir, submissions=[run_full])
    assert len(fam_full["reconstructions"]) == 1
    rec_f = fam_full["reconstructions"][0]
    assert rec_f["has_eval_report"] is True
    assert rec_f["has_run_summary"] is True
    assert rec_f["has_substance_audit"] is True
    assert rec_f["telemetry"]["turn_count"] == 42
    assert rec_f["telemetry"]["tool_call_count"] == 77
    assert rec_f["telemetry"]["compactions_total"] == 3
    assert rec_f["scorecard"]["phylogeny"]["root_exact"] is True
    assert rec_f["scorecard"]["proto"]["validated_target"]["raw_exact_rate"] == pytest.approx(0.8333)
    assert rec_f["scorecard"]["substance_audit"]["advisory_count"] == 1
    assert len(rec_f["borrowings_comparison"]) == 2
    assert len(rec_f["semantic_shifts_comparison"]["model_shifts"]) == 1

    # Concept statuses cover exact, near, mismatch, and unreconstructed
    cids = [c["id"] for c in fam_full["concepts"]]
    root_id = fam_full["tree"]["root_id"]
    assert rec_f["concepts"][cids[0]]["node_comparisons"][root_id]["status"] == "exact"
    assert rec_f["concepts"][cids[1]]["node_comparisons"][root_id]["status"] == "near"
    assert rec_f["concepts"][cids[2]]["node_comparisons"][root_id]["status"] == "mismatch"
    assert rec_f["concepts"][cids[3]]["node_comparisons"][root_id]["status"] == "unreconstructed"

    # Bare submission JSON file directly (NO eval_report.json, NO run_summary.json, NO R07 audit)
    fam_bare = extract_family_view_payload(bdir, submissions=[run_bare / "synthphylo_submission.json"])
    rec_b = fam_bare["reconstructions"][0]
    assert rec_b["has_eval_report"] is False
    assert rec_b["has_run_summary"] is False
    assert rec_b["has_substance_audit"] is False
    assert rec_b["matched_node_map"]["Root"] == root_id
    # Unmatched model clades appear in internal_nodes_order as model_only, missing true clades as gt_only
    kinds = {n["kind"] for n in rec_b["internal_nodes_order"]}
    assert "matched" in kinds
    assert "model_only" in kinds
    assert rec_b["concepts"][cids[0]]["node_comparisons"][root_id]["status"] == "exact"
    assert rec_b["concepts"][cids[2]]["node_comparisons"][root_id]["status"] == "mismatch"
    assert rec_b["concepts"][cids[3]]["node_comparisons"][root_id]["status"] == "unreconstructed"
    assert rec_b["scorecard"]["proto"]["overall"]["raw_exact_rate"] is not None


def test_multi_family_multi_run_submissions_and_cli_inspect(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify repeatable --submission auto-matching, multi-run per family, explicit FAMILY=PATH, and CLI output."""
    b1 = _build_blind_bundle(tmp_path / "b1", family_id="SYNTH_M1", seed=81, num_leaves=3)
    b2 = _build_blind_bundle(tmp_path / "b2", family_id="SYNTH_M2", seed=82, num_leaves=4)

    r1_a = _make_synthetic_submission(b1, tmp_path / "r1_a", include_eval_report=True)
    r1_b = _make_synthetic_submission(b1, tmp_path / "r1_b", include_eval_report=False)
    r2_a = _make_synthetic_submission(b2, tmp_path / "r2_a", dataset_id="CUSTOM_OTHER_ID", include_eval_report=True)

    out_html = tmp_path / "multi_recon.html"
    out_json = tmp_path / "multi_recon.json"

    rc = cli_main(
        [
            "inspect",
            str(b1),
            str(b2),
            "--submission",
            str(r1_a),
            "--submission",
            f"alt_run={r1_b}",
            "--submission",
            f"SYNTH_M2={r2_a}",
            "--output",
            str(out_html),
            "--export-json",
            str(out_json),
            "--json",
        ]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["num_families"] == 2
    assert cli_out["submissions_attached"] == 3

    exported = json.loads(out_json.read_text(encoding="utf-8"))
    f1, f2 = exported["families"]
    assert f1["family_id"] == "SYNTH_M1"
    assert [r["label"] for r in f1["reconstructions"]] == ["r1_a", "alt_run"]
    assert f2["family_id"] == "SYNTH_M2"
    assert [r["label"] for r in f2["reconstructions"]] == ["r2_a"]

    html_text = out_html.read_text(encoding="utf-8")
    _assert_antigravity_token_hygiene(html_text)
    assert "renderReconstructionTab" in html_text

    # Positional 1:1 fallback when dataset_ids don't match family_ids
    r1_pos = _make_synthetic_submission(b1, tmp_path / "r1_pos", dataset_id="UNMATCHED_1", include_eval_report=False)
    r2_pos = _make_synthetic_submission(b2, tmp_path / "r2_pos", dataset_id="UNMATCHED_2", include_eval_report=False)
    pos_payload = extract_multi_family_payload([b1, b2], submissions=[r1_pos, r2_pos])
    assert len(pos_payload["families"][0]["reconstructions"]) == 1
    assert len(pos_payload["families"][1]["reconstructions"]) == 1

    # Unmatchable single submission across 2 families raises ValueError (exit code 2)
    bad_rc = cli_main(
        [
            "inspect",
            str(b1),
            str(b2),
            "--submission",
            str(r1_pos),
            "--output",
            str(tmp_path / "bad_sub.html"),
        ]
    )
    assert bad_rc == 2


def test_reconstruction_tab_jsc_rendering_multi_run_and_xss_hygiene(tmp_path: Path) -> None:
    """Headless JavaScriptCore verification of Tab 5 (multi-run pills, filters, trees, XSS escaping)."""
    from conlang_cognate_generation.viz.html_renderer import _APP_SCRIPT_JS

    bdir = _build_blind_bundle(tmp_path, family_id="SYNTH_JSC_RECON", seed=91, num_leaves=4)
    r_ok = _make_synthetic_submission(bdir, tmp_path / "run_ok", include_eval_report=True, unmatched_split=False)
    r_alt = _make_synthetic_submission(bdir, tmp_path / "run_alt", include_eval_report=True, unmatched_split=True)

    payload = extract_multi_family_payload([bdir], submissions=[r_ok, r_alt])
    standalone_html = render_family_inspector_html(payload, antigravity_ui=False)
    ag_html = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(standalone_html)
    _assert_antigravity_token_hygiene(ag_html)

    # Inject XSS payload into submission fields
    xss_payload = json.loads(json.dumps(payload))
    xss_str = "<script>alert('xss_recon')</script>"
    rec0 = xss_payload["families"][0]["reconstructions"][0]
    rec0["label"] = xss_str
    rec0["telemetry"]["run_id"] = xss_str
    for rlist in rec0["branch_rules"].values():
        for r in rlist:
            r["dsl"] = xss_str
    if rec0["scorecard"]["substance_audit"] and rec0["scorecard"]["substance_audit"]["findings"]:
        rec0["scorecard"]["substance_audit"]["findings"][0]["summary"] = xss_str

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        app_p = tmp_path / "app_recon.js"
        pay_p = tmp_path / "pay_recon.json"
        xss_p = tmp_path / "xss_recon.json"
        app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
        pay_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        xss_p.write_text(json.dumps(xss_payload, ensure_ascii=False), encoding="utf-8")

        harness = r"""
        const appSrc = read(APP_JS_PATH);
        const pay = JSON.parse(read(PAY_PATH));
        const xssPay = JSON.parse(read(XSS_PATH));
        new Function(appSrc);

        globalThis.window = globalThis;
        globalThis.addEventListener = function() {};
        globalThis.getComputedStyle = function() { return { getPropertyValue() { return '#3b82f6'; } }; };
        globalThis.document = {
          title: 'Recon JSC Audit',
          readyState: 'complete',
          documentElement: { style: { setProperty() {} }, getAttribute() { return 'dark'; } },
          getElementById() { return null; },
          querySelectorAll() { return []; },
          addEventListener() {},
        };
        eval(appSrc.replace(
          "  boot();",
          "  globalThis.__SP_RECON__ = { state, initFamilyDefaults, initReconDefaultsForRun, renderReconstructionTab };"
        ));
        const app = globalThis.__SP_RECON__;
        const fam = pay.families[0];
        app.state.families = [fam];
        app.initFamilyDefaults(fam);

        // Run 0 (matched tree) + Run selector pills
        const html0 = app.renderReconstructionTab(fam);
        for (const m of [
          'data-recon-run-idx="0"',
          'data-recon-run-idx="1"',
          'Leaf Mapping:',
          '1. Phylogeny',
          '2. Proto-Forms',
          '3. Rules &amp; Chronology',
          '4. Cognacy &amp; Morph.',
          '5. Loans &amp; Shifts',
          '6. R07 Substance Audit',
          'Ground-Truth Phylogeny',
          'Model-Reconstructed Cladogram',
          'Node-by-Node Proto-Form Comparison',
          'Cross-Concept Semantic Shifts Comparison',
          'Near Match (NED ≤ 0.10)',
        ]) {
          if (!html0.includes(m)) throw new Error('Missing Tab 5 marker: ' + m);
        }
        if (html0.includes('NaN') || html0.includes('undefined')) {
          throw new Error('Tab 5 run 0 output contains NaN or undefined');
        }

        // Switch to Run 1 (unmatched split + polytomy)
        app.state.reconRunIdx = 1;
        app.initReconDefaultsForRun(fam, fam.reconstructions[1]);
        const html1 = app.renderReconstructionTab(fam);
        if (!html1.includes('Unmatched split')) throw new Error('Missing Unmatched split label on Run 1');
        if (html1.includes('NaN') || html1.includes('undefined')) {
          throw new Error('Tab 5 run 1 output contains NaN or undefined');
        }

        // Exercise all filters
        for (const fid of ['all', 'exact', 'near', 'mismatch', 'unreconstructed', 'validated', 'loans', 'shifts']) {
          app.state.reconConceptFilter = fid;
          const out = app.renderReconstructionTab(fam);
          if (out.includes('NaN') || out.includes('undefined')) throw new Error('Filter ' + fid + ' produced NaN/undefined');
        }

        // XSS escaping check
        const xFam = xssPay.families[0];
        app.state.families = [xFam];
        app.initFamilyDefaults(xFam);
        const xHtml = app.renderReconstructionTab(xFam);
        if (xHtml.includes("<script>alert('xss_recon')</script>")) {
          throw new Error('Unescaped XSS payload in Tab 5!');
        }
        if (!xHtml.includes('&lt;script&gt;alert(&#39;xss_recon&#39;)&lt;/script&gt;')) {
          throw new Error('Expected escaped XSS string missing in Tab 5!');
        }
        print('OK_RECON_JSC_XSS');
        """
        script = (
            f"const APP_JS_PATH = {str(app_p)!r};\n"
            f"const PAY_PATH = {str(pay_p)!r};\n"
            f"const XSS_PATH = {str(xss_p)!r};\n"
            + harness
        )
        res = subprocess.run([str(jsc), "-e", script], capture_output=True, text=True)
        assert res.returncode == 0, f"JSC Recon audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_RECON_JSC_XSS" in res.stdout


def test_inspector_navigation_and_interactive_affordance_markers(golden_bundle_dir: Path) -> None:
    """Verify segmented site navigation, wrapping family picker, SVG hover groups, and keyboard-accessible rows."""
    payload = extract_family_view_payload(golden_bundle_dir)
    html_text = render_family_inspector_html(payload, walkthrough_href="./", antigravity_ui=False)
    _assert_antigravity_token_hygiene(html_text)
    for marker in (
        'class="sp-site-nav-group"',
        'class="sp-site-nav-btn"',
        'class="sp-site-nav-active"',
        ".sp-fam-btn",
        ".sp-branch-grp:hover .sp-branch-vis",
        ".sp-node-grp:hover .sp-node-lbl",
        ".sp-ora-cell-btn",
        'tabindex="0" role="button"',
        "Click any node or branch",
        "Click any cell to inspect",
        'rel="icon"',
    ):
        assert marker in html_text, f"Missing interactive affordance marker: {marker}"


# ---------------------------------------------------------------------------
# 10. v2 Phonotactics, Prosodic Stress & rule_extensions.json Inspector Tests
# ---------------------------------------------------------------------------


def test_v2_prosody_stress_grammar_and_rule_extensions_extraction_and_jsc(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify v2 stress_system, syllable_grammar, leaf_stress_transcribed, ˈ rendering, prosody_shift, rule_extensions, and v1 fallback."""
    import shutil
    from conlang_cognate_generation.viz.html_renderer import _APP_SCRIPT_JS

    # 1. Build a realistic v2 blind-leaf bundle directly from the simulator (with lexical stress + leaf ˈ transcription + rule_extensions.json)
    base = SimulationConfig.from_preset(PresetName.FUSIONAL_PARADIGMATIC.value)
    cfg = base.model_copy(
        update={
            "family_id": "SYNTH_V2_TEST_01",
            "seed": 202,
            "tree": base.tree.model_copy(update={"num_leaves": 4}),
            "lexicon": base.lexicon.model_copy(update={"num_core_concepts": 12}),
            "phonology": base.phonology.model_copy(
                update={
                    "stress_system": "lexical",
                    "leaf_stress_transcription_probability": 0.5,
                }
            ),
            "emit_workbench_payload": False,
        }
    )
    sim_bundle = simulate_family(cfg)
    v2_dir = export_simulation_bundle(
        sim_bundle,
        tmp_path / "v2_blind",
        emit_workbench_payload=False,
        export_paradigms=True,
        export_schemas=False,
        blind_leaf_bundle=True,
    ).bundle_root

    # Ensure deterministic prosody_shift (standalone stress shift + syllable drift), lexical root stress, and leaf_stress_transcribed mix
    pl_path = v2_dir / "truth" / "proto_lexicons.json"
    pl_data = json.loads(pl_path.read_text(encoding="utf-8"))
    pl_data["node_stress_systems"]["N00"] = "lexical"
    pl_data["leaf_stress_transcribed"] = {"L01": True, "L02": False, "L03": True, "L04": False}
    pl_path.write_text(json.dumps(pl_data, ensure_ascii=False), encoding="utf-8")

    # Ensure L01's blind form carries explicit ˈ in solver_input/cldf/forms.csv
    true_to_blind = {v: k for k, v in pl_data["blind_leaf_id_map"].items()}
    l01_blind = true_to_blind["L01"]
    forms_csv = v2_dir / "solver_input" / "cldf" / "forms.csv"
    import csv as _csv

    with forms_csv.open("r", encoding="utf-8", newline="") as fh:
        f_rows = list(_csv.DictReader(fh))
        f_fieldnames = list(f_rows[0].keys())
    injected_leaf_stress = False
    for r in f_rows:
        if r["Language_ID"] == l01_blind and "ˈ" not in r["Form"]:
            toks = r["Segments"].split()
            for idx, tok in enumerate(toks):
                if tok in ("a", "e", "i", "o", "u", "aː", "eː", "iː", "oː", "uː"):
                    toks[idx] = "ˈ" + tok
                    r["Segments"] = " ".join(toks)
                    r["Form"] = "".join(t for t in toks if t not in ("+", "-"))
                    injected_leaf_stress = True
                    break
            if injected_leaf_stress:
                break
    with forms_csv.open("w", encoding="utf-8", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=f_fieldnames)
        w.writeheader()
        w.writerows(f_rows)

    # Inject both standalone_stress_shift & syllable_grammar_drift events on first branch
    br_data = json.loads((v2_dir / "truth" / "branch_rules.json").read_text(encoding="utf-8"))
    first_branch_id = br_data["rules"][0]["branch_id"]
    ev_path = v2_dir / "truth" / "events.json"
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
    ev_data["events"].extend(
        [
            {
                "event_id": "EVT_V2_STRESS_SHIFT",
                "branch_id": first_branch_id,
                "step_order": 90,
                "time_from_root_ky": 0.85,
                "event_kind": "prosody_shift",
                "rule_id": None,
                "donor_node_id": None,
                "affected_concept_ids": ["CONCEPT_001"],
                "affected_form_ids": [],
                "details": {
                    "previous_stress_system": "lexical",
                    "reanalyzed_stress_system": "penultimate",
                    "previous_max_onset": 2,
                    "max_onset": 2,
                    "previous_max_coda": 1,
                    "max_coda": 1,
                    "reason": "standalone_stress_shift",
                },
            },
            {
                "event_id": "EVT_V2_SYL_DRIFT",
                "branch_id": first_branch_id,
                "step_order": 91,
                "time_from_root_ky": 1.45,
                "event_kind": "prosody_shift",
                "rule_id": None,
                "donor_node_id": None,
                "affected_concept_ids": [],
                "affected_form_ids": [],
                "details": {
                    "previous_stress_system": "penultimate",
                    "reanalyzed_stress_system": "penultimate",
                    "previous_max_onset": 2,
                    "max_onset": 1,
                    "previous_max_coda": 1,
                    "max_coda": 0,
                    "reason": "syllable_grammar_drift",
                },
            },
        ]
    )
    ev_path.write_text(json.dumps(ev_data, ensure_ascii=False), encoding="utf-8")

    payload = extract_family_view_payload(v2_dir)

    # Summary checks
    assert payload["summary"]["has_rule_extensions"] is True
    assert payload["summary"]["stress_transcribed_leaf_count"] == 2
    assert payload["summary"]["prosody_shift_count"] >= 2
    assert "lexical" in payload["summary"]["stress_systems"]
    assert payload["summary"]["syllable_grammars"]

    # Node & leaf prosody metadata
    nodes = {n["id"]: n for n in payload["tree"]["nodes"]}
    assert nodes["N00"]["stress_system"] == "lexical"
    assert {"max_onset", "max_coda", "label"} <= set(nodes["N00"]["syllable_grammar"])
    assert nodes["L01"]["stress_transcribed"] is True
    assert nodes["L02"]["stress_transcribed"] is False

    # Branch prosody shifts metadata
    branches = {b["id"]: b for b in payload["tree"]["branches"]}
    assert branches[first_branch_id]["prosody_shift_count"] >= 2
    ps_summaries = [ps["summary"] for ps in branches[first_branch_id]["prosody_shifts"]]
    assert any("stress shift: lexical → penultimate" in s for s in ps_summaries)
    assert any("syllable drift: max_coda 1 → 0" in s for s in ps_summaries)

    # Exact rule_extensions.json attached to branch rules
    ext_rules = [
        r for rlist in payload["branch_rules"].values() for r in rlist if "extension" in r
    ]
    assert ext_rules, "Expected truth/rule_extensions.json attached to branch rules"
    with_samples = [r for r in ext_rules if r["extension"]["firing_count"] > 0]
    assert with_samples
    sample_ext = with_samples[0]["extension"]
    assert sample_ext["firing_count"] >= len(sample_ext["samples"]) >= 1
    assert len(sample_ext["samples"]) <= 6
    assert {"concept_id", "before", "after"} <= set(sample_ext["samples"][0])

    # Proto-forms carry stressed_vowel_index + stressed_token_index + stress_marked_form WITHOUT mutating raw form/tokens
    root_c1 = payload["forms"]["CONCEPT_001"]["N00"][0]
    assert root_c1["stressed_vowel_index"] is not None
    assert root_c1["stressed_token_index"] is not None
    assert "ˈ" in root_c1["stress_marked_form"]
    assert "ˈ" not in root_c1["form"]

    # Stress-transcribed leaf forms carry ˈ directly from solver_input/cldf/forms.csv
    l01_forms = [
        f
        for by_node in payload["forms"].values()
        for f in by_node.get("L01", ())
        if f.get("has_stress_mark")
    ]
    assert l01_forms, "Expected stress-transcribed L01 leaf forms with ˈ"

    # Paradigms carry stressed_token_index on proto-nodes and transcribed leaves (not unmarked leaves)
    par_c1 = payload["paradigms"]["by_concept"]["CONCEPT_001"]["by_node"]
    n00_cit_cell = par_c1["N00"]["citation_cell_id"]
    assert "stressed_token_index" in par_c1["N00"]["cells"][n00_cit_cell]
    l01_cit_cell = par_c1["L01"]["citation_cell_id"]
    assert "stressed_token_index" in par_c1["L01"]["cells"][l01_cit_cell]
    l02_cit_cell = par_c1["L02"]["citation_cell_id"]
    assert "stressed_token_index" not in par_c1["L02"]["cells"][l02_cit_cell]

    # 2. Backward compatibility: strip rule_extensions.json and leaf_stress_transcribed (v1 bundle)
    v1_dir = tmp_path / "v1_compat"
    shutil.copytree(golden_bundle_dir, v1_dir)
    if (v1_dir / "truth" / "rule_extensions.json").is_file():
        (v1_dir / "truth" / "rule_extensions.json").unlink()
    v1_pl_path = v1_dir / "truth" / "proto_lexicons.json"
    v1_pl = json.loads(v1_pl_path.read_text(encoding="utf-8"))
    v1_pl.pop("leaf_stress_transcribed", None)
    v1_pl_path.write_text(json.dumps(v1_pl, ensure_ascii=False), encoding="utf-8")

    v1_payload = extract_family_view_payload(v1_dir)
    assert v1_payload["summary"]["has_rule_extensions"] is False
    assert "stress_transcribed_leaf_count" not in v1_payload["summary"]
    assert all("stress_transcribed" not in n for n in v1_payload["tree"]["nodes"] if n["is_leaf"])
    assert all("extension" not in r for rlist in v1_payload["branch_rules"].values() for r in rlist)

    # 3. HTML hygiene + headless JavaScriptCore rendering & XSS verification
    html_text = render_family_inspector_html([payload, v1_payload][0], antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        app_p = tmp_path / "app_v2.js"
        pay_p = tmp_path / "pay_v2.json"
        v1_p = tmp_path / "pay_v1.json"
        xss_p = tmp_path / "pay_v2_xss.json"

        xss_payload = json.loads(json.dumps(payload))
        evil = "<script>alert('v2_xss')</script>"
        for rlist in xss_payload["branch_rules"].values():
            for r in rlist:
                if "extension" in r and r["extension"]["samples"]:
                    r["extension"]["samples"][0]["before"] = evil
                    r["extension"]["samples"][0]["after"] = evil
                    break

        app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
        pay_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        v1_p.write_text(json.dumps(v1_payload, ensure_ascii=False), encoding="utf-8")
        xss_p.write_text(json.dumps(xss_payload, ensure_ascii=False), encoding="utf-8")

        target_branch_js = json.dumps(first_branch_id)
        harness = f"""
        const appSrc = read({str(app_p)!r});
        const v2Fam = JSON.parse(read({str(pay_p)!r}));
        const v1Fam = JSON.parse(read({str(v1_p)!r}));
        const xssFam = JSON.parse(read({str(xss_p)!r}));
        new Function(appSrc);

        globalThis.window = globalThis;
        globalThis.addEventListener = function() {{}};
        globalThis.getComputedStyle = function() {{ return {{ getPropertyValue() {{ return '#3b82f6'; }} }}; }};
        globalThis.document = {{
          title: 'V2 JSC Audit',
          readyState: 'complete',
          documentElement: {{ style: {{ setProperty() {{}} }}, getAttribute() {{ return 'dark'; }} }},
          getElementById() {{ return null; }},
          querySelectorAll() {{ return []; }},
          addEventListener() {{}},
        }};
        eval(appSrc.replace(
          "  boot();",
          "  globalThis.__SP_V2__ = {{ state, initFamilyDefaults, renderPhyloTab, renderConceptTab, renderParadigmTab, renderOracleTab }};"
        ));
        const app = globalThis.__SP_V2__;
        app.state.families = [v2Fam, v1Fam];
        app.initFamilyDefaults(v2Fam);
        app.state.selectedBranchId = {target_branch_js};
        app.state.selectedNodeId = 'L01';

        const tab1 = app.renderPhyloTab(v2Fam);
        for (const m of [
          'Stress: ',
          'Syllables: ',
          'ˈ transcribed',
          'unmarked',
          'Standalone stress shift',
          'Syllable-template drift',
          'Prosody &amp; Syllable-Template Shifts on Branch',
          'Node &amp; Leaf Prosody / Syllable Grammar Overview',
          'Firings:',
        ]) {{
          if (!tab1.includes(m)) throw new Error('Missing v2 Tab 1 marker: ' + m);
        }}
        if (tab1.includes('NaN') || tab1.includes('undefined')) {{
          throw new Error('v2 Tab 1 contains NaN/undefined');
        }}

        app.state.selectedConceptId = 'CONCEPT_001';
        app.state.traceTargetNodeId = 'L01';
        const tab2 = app.renderConceptTab(v2Fam);
        if (!tab2.includes('title="Primary stress">ˈ</span>')) {{
          throw new Error('Missing primary stress ˈ highlight in Tab 2');
        }}
        if (tab2.includes('NaN') || tab2.includes('undefined')) {{
          throw new Error('v2 Tab 2 contains NaN/undefined');
        }}

        app.state.paradigmConceptId = 'CONCEPT_001';
        const tab3 = app.renderParadigmTab(v2Fam);
        if (!tab3.includes('title="Primary stress">ˈ</span>')) {{
          throw new Error('Missing primary stress ˈ highlight in Tab 3');
        }}

        // v1 backward-compatible family renders cleanly without v2-only fields
        app.state.familyIdx = 1;
        app.initFamilyDefaults(v1Fam);
        const v1Tab1 = app.renderPhyloTab(v1Fam);
        if (v1Tab1.includes('NaN') || v1Tab1.includes('undefined')) {{
          throw new Error('v1 Tab 1 contains NaN/undefined');
        }}

        // XSS escaping on rule_extensions samples
        app.state.families = [xssFam];
        app.state.familyIdx = 0;
        app.initFamilyDefaults(xssFam);
        const xssBranch = Object.keys(xssFam.branch_rules).find(bid =>
          (xssFam.branch_rules[bid] || []).some(r => r.extension && r.extension.samples && r.extension.samples.length)
        );
        app.state.selectedBranchId = xssBranch;
        const xTab1 = app.renderPhyloTab(xssFam);
        if (xTab1.includes("<script>alert('v2_xss')</script>")) {{
          throw new Error('Unescaped XSS in rule_extensions sample!');
        }}
        if (!xTab1.includes('&lt;script&gt;alert(&#39;v2_xss&#39;)&lt;/script&gt;')) {{
          throw new Error('Missing escaped XSS string in rule_extensions sample!');
        }}
        print('OK_V2_JSC_AUDIT');
        """
        res = subprocess.run([str(jsc), "-e", harness], capture_output=True, text=True)
        assert res.returncode == 0, f"JSC v2 audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_V2_JSC_AUDIT" in res.stdout


# ---------------------------------------------------------------------------
# 11. v21 Telemetry: WALS Tails, Compound ˈ/ˌ Stress, Citation Rule Firings,
#     and Tonal Regime / Attested Tone Categories
# ---------------------------------------------------------------------------


def test_v21_wals_tails_compound_stress_citation_firings_and_tonal_categories(
    golden_bundle_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify extraction, backward compatibility, XSS safety, and JSC rendering of all v21 fields."""
    import shutil
    from conlang_cognate_generation.viz.html_renderer import _APP_SCRIPT_JS

    # Build a synthetic v21 bundle cloned from golden_bundle_dir with all 4 v21 sidecars/fields
    v21_dir = tmp_path / "v21_bundle"
    shutil.copytree(golden_bundle_dir, v21_dir)
    truth_dir = v21_dir / "truth"

    # 1. WALS Rare Typological Tail Telemetry (truth/typology_tail_events.json)
    tail_payload = {
        "schema_version": "synthphylo-typology-tails-v1",
        "family_id": "SYNTH_GOLDEN_001",
        "events": [
            {
                "branch_id": "N00->N01",
                "node_id": "N01",
                "tag": "no_mid_vowel_in_5v_system",
                "mult": 0.2,
                "rule_ids": ["R_N00_to_N01_0001", "R_N00_to_N01_0002"],
                "leaf_ids": ["L01", "L02"],
                "pre_count": 24,
                "post_count": 22,
            }
        ],
        "leaf_tail_tags": {
            "L01": ["no_mid_vowel_in_5v_system", "no_coronal_oral_stops"],
        },
    }
    (truth_dir / "typology_tail_events.json").write_text(
        json.dumps(tail_payload, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Compound Primary (ˈ) & Secondary (ˌ) Stress + Tonal Constraint Configs & Attested Categories
    pl_path = truth_dir / "proto_lexicons.json"
    pl_data = json.loads(pl_path.read_text(encoding="utf-8"))
    # Annotate CONCEPT_009 compound at N00 (*ka+pata -> vowels at indices 0, 1, 2) with plural stressed_vowel_indices
    patched_cmpd = False
    for pf in pl_data["proto_forms"]:
        if pf["node_id"] == "N00" and pf["concept_id"] == "CONCEPT_009":
            pf["stressed_vowel_index"] = 0
            pf["stressed_vowel_indices"] = [0, 1]
            patched_cmpd = True
            break
    assert patched_cmpd, "Expected CONCEPT_009 at N00 in golden fixture"

    pl_data["node_tone_constraint_configs"] = {
        "N00": {
            "tone_regime": "atonal",
            "tone_domain": "none",
            "affix_tone_policy": "toneless",
            "sandhi_regime": "none",
            "checked_tone_categories": [],
        },
        "N01": {
            "tone_regime": "simple",
            "tone_domain": "word_culminative",
            "affix_tone_policy": "toneless",
            "sandhi_regime": "none",
            "checked_tone_categories": [],
        },
        "L01": {
            "tone_regime": "complex",
            "tone_domain": "omnisyllabic_contour",
            "affix_tone_policy": "toneless",
            "sandhi_regime": "right_dominant",
            "checked_tone_categories": ["D1"],
        },
        "L03": {
            "tone_regime": "atonal",
            "tone_domain": "none",
            "affix_tone_policy": "toneless",
            "sandhi_regime": "none",
            "checked_tone_categories": [],
        },
    }
    pl_data["node_tone_realizations"] = {
        "N01": {"H": "⁵⁵"},
        "L01": {"A1": "²¹", "B1": "⁵⁵", "D1": "³³"},
    }
    pl_data["node_attested_tone_categories"] = {
        "N01": ["H"],
        "L01": ["A1", "B1", "D1"],
    }
    pl_path.write_text(json.dumps(pl_data, ensure_ascii=False), encoding="utf-8")

    # 3. Citation-Scoped vs. Full-Grammar Rule Extensions (mixed + paradigm-only)
    br_data = json.loads((truth_dir / "branch_rules.json").read_text(encoding="utf-8"))
    n00_n01_rules = [r for r in br_data["rules"] if r["branch_id"] == "N00->N01"]
    assert len(n00_n01_rules) >= 1
    first_rid = n00_n01_rules[0]["rule_id"]
    # Add a second rule on N00->N01 if needed so we can test both mixed and paradigm-only
    if len(n00_n01_rules) < 2:
        second_rule = json.loads(json.dumps(n00_n01_rules[0]))
        second_rule["rule_id"] = "R_N00_to_N01_PAR_ONLY"
        second_rule["step_order"] = int(second_rule["step_order"]) + 1
        second_rule["dsl_projection"] = "d > t / _ #"
        br_data["rules"].append(second_rule)
        (truth_dir / "branch_rules.json").write_text(
            json.dumps(br_data, ensure_ascii=False), encoding="utf-8"
        )
        second_rid = "R_N00_to_N01_PAR_ONLY"
    else:
        second_rid = n00_n01_rules[1]["rule_id"]

    rext_payload = {
        "schema_version": "synthphylo-rule-extensions-v21",
        "family_id": "SYNTH_GOLDEN_001",
        "rule_extensions": [
            {
                "branch_id": "N00->N01",
                "rule_id": first_rid,
                "step_order": 1,
                "operation": "substitute",
                "extension_triples": [
                    ["CONCEPT_001", "k", "tʃ"],
                    ["CONCEPT_002", "k", "tʃ"],
                    ["CONCEPT_003", "g", "dʒ"],
                ],
                "affected_concept_ids": ["CONCEPT_001", "CONCEPT_002", "CONCEPT_003"],
                "citation_extension_triples": [
                    ["CONCEPT_003", "g", "dʒ"],
                ],
                "citation_affected_concept_ids": ["CONCEPT_003"],
            },
            {
                "branch_id": "N00->N01",
                "rule_id": second_rid,
                "step_order": 2,
                "operation": "substitute",
                "extension_triples": [
                    ["CONCEPT_010", "d", "t"],
                    ["CONCEPT_011", "d", "t"],
                ],
                "affected_concept_ids": ["CONCEPT_010", "CONCEPT_011"],
                "citation_extension_triples": [],
                "citation_affected_concept_ids": [],
            },
        ],
    }
    (truth_dir / "rule_extensions.json").write_text(
        json.dumps(rext_payload, ensure_ascii=False), encoding="utf-8"
    )

    payload = extract_family_view_payload(v21_dir)

    # Assert WALS tail telemetry extraction
    assert payload["summary"]["typology_tail_event_count"] == 1
    assert payload["summary"]["leaf_tail_tag_count"] == 2
    assert len(payload["typology_tail_events"]["events"]) == 1
    assert payload["typology_tail_events"]["leaf_tail_tags"]["L01"] == [
        "no_mid_vowel_in_5v_system",
        "no_coronal_oral_stops",
    ]
    nodes = {n["id"]: n for n in payload["tree"]["nodes"]}
    branches = {b["id"]: b for b in payload["tree"]["branches"]}
    assert nodes["L01"]["tail_tags"] == ["no_mid_vowel_in_5v_system", "no_coronal_oral_stops"]
    assert "tail_tags" not in nodes["L03"]
    assert branches["N00->N01"]["tail_event_count"] == 1
    assert branches["N00->N01"]["tail_events"][0]["tag"] == "no_mid_vowel_in_5v_system"
    assert branches["N00->N01"]["tail_events"][0]["multiplier"] == pytest.approx(0.2)
    assert branches["N00->N01"]["tail_events"][0]["rule_id"] == "R_N00_to_N01_0002"

    # Assert compound primary (ˈ) & secondary (ˌ) stress without mutating raw form/tokens
    c9_n00 = payload["forms"]["CONCEPT_009"]["N00"][0]
    assert c9_n00["form"] == "kapata"
    assert c9_n00["tokens"] == ["k", "a", "+", "p", "a", "t", "a"]
    assert c9_n00["stressed_vowel_index"] == 0
    assert c9_n00["stressed_vowel_indices"] == [0, 1]
    assert c9_n00["stressed_token_index"] == 1
    assert c9_n00["secondary_stressed_token_indices"] == [4]
    assert c9_n00["stress_marked_form"] == "kˈapˌata"

    # Assert citation-scoped vs. full-grammar rule extensions
    r_by_id = {r["rule_id"]: r for r in payload["branch_rules"]["N00->N01"]}
    ext_mixed = r_by_id[first_rid]["extension"]
    assert ext_mixed["firing_count"] == 3
    assert ext_mixed["concept_count"] == 3
    assert ext_mixed["citation_firing_count"] == 1
    assert ext_mixed["citation_concept_count"] == 1
    assert ext_mixed["samples_scope"] == "citation"
    assert ext_mixed["paradigm_only"] is False
    # Observable citation triple is preferred over non-citation triples
    assert ext_mixed["samples"] == [{"concept_id": "CONCEPT_003", "before": "g", "after": "dʒ"}]

    ext_par = r_by_id[second_rid]["extension"]
    assert ext_par["firing_count"] == 2
    assert ext_par["citation_firing_count"] == 0
    assert ext_par["citation_concept_count"] == 0
    assert ext_par["samples_scope"] == "full"
    assert ext_par["paradigm_only"] is True
    # Automatic fallback to extension_triples when citation_extension_triples is empty
    assert len(ext_par["samples"]) == 2
    assert ext_par["samples"][0]["concept_id"] == "CONCEPT_010"

    # Assert tonal regime & live attested tone categories (and clean omission on atonal nodes)
    assert nodes["L01"]["tone_regime"] == "complex"
    assert nodes["L01"]["tone_domain"] == "omnisyllabic_contour"
    assert nodes["L01"]["tone_meta"]["sandhi_regime"] == "right_dominant"
    assert nodes["L01"]["attested_tone_categories"] == [
        {"category": "A1", "chao": "²¹"},
        {"category": "B1", "chao": "⁵⁵"},
        {"category": "D1", "chao": "³³", "checked": True},
    ]
    assert nodes["N01"]["tone_regime"] == "simple"
    assert nodes["N01"]["attested_tone_categories"] == [{"category": "H", "chao": "⁵⁵"}]
    # Atonal nodes omit tone_regime, tone_domain, attested_tone_categories, and tone_meta cleanly
    for atonal_nid in ("N00", "L03"):
        assert "tone_regime" not in nodes[atonal_nid]
        assert "tone_domain" not in nodes[atonal_nid]
        assert "attested_tone_categories" not in nodes[atonal_nid]
        assert "tone_meta" not in nodes[atonal_nid]

    # Backward compatibility check: pre-v21 bundle without typology_tail_events.json / v21 tone configs
    old_dir = tmp_path / "pre_v21_bundle"
    shutil.copytree(golden_bundle_dir, old_dir)
    if (old_dir / "truth" / "typology_tail_events.json").is_file():
        (old_dir / "truth" / "typology_tail_events.json").unlink()
    old_pl_path = old_dir / "truth" / "proto_lexicons.json"
    old_pl = json.loads(old_pl_path.read_text(encoding="utf-8"))
    old_pl.pop("node_tone_constraint_configs", None)
    old_pl.pop("node_attested_tone_categories", None)
    old_pl_path.write_text(json.dumps(old_pl, ensure_ascii=False), encoding="utf-8")

    old_payload = extract_family_view_payload(old_dir)
    assert "typology_tail_events" not in old_payload
    assert "typology_tail_event_count" not in old_payload["summary"]
    assert all("tail_tags" not in n for n in old_payload["tree"]["nodes"])
    assert all("tail_events" not in b for b in old_payload["tree"]["branches"])

    # HTML hygiene + headless JavaScriptCore rendering & XSS verification
    html_text = render_family_inspector_html(payload, antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        app_p = tmp_path / "app_v21.js"
        pay_p = tmp_path / "pay_v21.json"
        xss_p = tmp_path / "pay_v21_xss.json"

        xss_payload = json.loads(json.dumps(payload))
        evil = "<script>alert('v21_xss')</script>"
        for b in xss_payload["tree"]["branches"]:
            if b["id"] == "N00->N01":
                b["tail_events"][0]["tag"] = evil
                b["tail_events"][0]["rule_id"] = evil
        for n in xss_payload["tree"]["nodes"]:
            if n["id"] == "L01":
                n["tail_tags"] = [evil]
                n["attested_tone_categories"][0]["category"] = evil

        app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
        pay_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        xss_p.write_text(json.dumps(xss_payload, ensure_ascii=False), encoding="utf-8")

        harness = f"""
        const appSrc = read({str(app_p)!r});
        const v21Fam = JSON.parse(read({str(pay_p)!r}));
        const xssFam = JSON.parse(read({str(xss_p)!r}));
        new Function(appSrc);

        globalThis.window = globalThis;
        globalThis.addEventListener = function() {{}};
        globalThis.getComputedStyle = function() {{ return {{ getPropertyValue() {{ return '#3b82f6'; }} }}; }};
        globalThis.document = {{
          title: 'V21 JSC Audit',
          readyState: 'complete',
          documentElement: {{ style: {{ setProperty() {{}} }}, getAttribute() {{ return 'dark'; }} }},
          getElementById() {{ return null; }},
          querySelectorAll() {{ return []; }},
          addEventListener() {{}},
        }};
        eval(appSrc.replace(
          "  boot();",
          "  globalThis.__SP_V21__ = {{ state, initFamilyDefaults, renderPhyloTab, renderConceptTab, renderParadigmTab, renderOracleTab }};"
        ));
        const app = globalThis.__SP_V21__;
        app.state.families = [v21Fam];
        app.initFamilyDefaults(v21Fam);
        app.state.selectedBranchId = 'N00->N01';
        app.state.selectedNodeId = 'L01';

        const tab1 = app.renderPhyloTab(v21Fam);
        for (const m of [
          'WALS Rare Typological Tail Events on Branch',
          'WALS: no mid vowel in 5V system',
          '×0.20',
          'R_N00_to_N01_0002',
          'WALS Rare Tails',
          'Tone Regime &amp; Categories',
          'Complex contour tone',
          'Omnisyllabic contour',
          'Right-dominant sandhi',
          'A1 <sup class="chao-tone">21</sup>',
          'D1 <sup class="chao-tone">33</sup>',
          '1 cit / 3 full firings (1/3 concepts)',
          '0 cit / 2 full firings (2 concepts)',
          'paradigm-only',
          'Firings:',
        ]) {{
          if (!tab1.includes(m)) throw new Error('Missing v21 Tab 1 marker: ' + m);
        }}
        if (tab1.includes('NaN') || tab1.includes('undefined')) {{
          throw new Error('v21 Tab 1 contains NaN/undefined');
        }}

        app.state.selectedConceptId = 'CONCEPT_009';
        app.state.traceTargetNodeId = 'L01';
        const tab2 = app.renderConceptTab(v21Fam);
        if (!tab2.includes('title="Primary stress">ˈ</span>')) {{
          throw new Error('Missing primary stress ˈ highlight in v21 Tab 2');
        }}
        if (!tab2.includes('title="Secondary stress">ˌ</span>')) {{
          throw new Error('Missing secondary stress ˌ highlight in v21 Tab 2');
        }}
        if (tab2.includes('NaN') || tab2.includes('undefined')) {{
          throw new Error('v21 Tab 2 contains NaN/undefined');
        }}

        // XSS escaping check on v21 fields
        app.state.families = [xssFam];
        app.initFamilyDefaults(xssFam);
        app.state.selectedBranchId = 'N00->N01';
        app.state.selectedNodeId = 'L01';
        const xTab1 = app.renderPhyloTab(xssFam);
        if (xTab1.includes("<script>alert('v21_xss')</script>")) {{
          throw new Error('Unescaped XSS in v21 fields!');
        }}
        if (!xTab1.includes('&lt;script&gt;alert(&#39;v21_xss&#39;)&lt;/script&gt;')) {{
          throw new Error('Expected escaped XSS string missing in v21 fields!');
        }}
        print('OK_V21_JSC_AUDIT');
        """
        res = subprocess.run([str(jsc), "-e", harness], capture_output=True, text=True)
        assert res.returncode == 0, f"JSC v21 audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_V21_JSC_AUDIT" in res.stdout


def test_chao_tone_superscript_rendering_and_xss_safety(
    golden_bundle_dir: Path, tmp_path: Path
) -> None:
    """Verify Chao tone runs [¹²³⁴⁵]+ render as semantic <sup class='chao-tone'>1-5</sup>
    with zero syllable dots, zero raw visible Chao digits, and strict attribute/XSS hygiene.
    """
    payload = extract_family_view_payload(golden_bundle_dir)

    # Inject CONCEPT_043-style multi-syllable contour form (*i⁴⁵ga⁵⁵be³¹) + rules/tones/oracle/recon
    fam = json.loads(json.dumps(payload))
    fam["concepts"].append(
        {
            "id": "CONCEPT_043",
            "name": "CONCEPT_043",
            "root_etymon_id": "ETY_ROOT_043",
            "root_blind_cog_id": "COG_0043",
            "has_loan": False,
            "has_sem_shift": False,
            "has_compound": False,
            "has_paradigm": False,
            "has_noise": False,
        }
    )
    fam["forms"]["CONCEPT_043"] = {
        "N00": [
            {
                "form_id": "F_N00_CONCEPT_043_citation",
                "node_id": "N00",
                "is_leaf": False,
                "form": "i⁴⁵ga⁵⁵be³¹",
                "tokens": ["i", "⁴⁵", "g", "a", "⁵⁵", "b", "e", "³¹"],
                "slices": [
                    {
                        "start": 1,
                        "end": 8,
                        "role": "root",
                        "etymon": "ETY_ROOT_043",
                        "blind_cog": "COG_0043",
                        "doubt": False,
                    }
                ],
                "etymon_id": "ETY_ROOT_043",
                "blind_cog_id": "COG_0043",
                "badges": ["TRANSPHON"],
            }
        ],
        "N01": [
            {
                "form_id": "F_N01_CONCEPT_043_citation",
                "node_id": "N01",
                "is_leaf": False,
                "form": "i⁴⁵ga⁵⁵be³¹",
                "tokens": ["i", "⁴⁵", "g", "a", "⁵⁵", "b", "e", "³¹"],
                "slices": [{"start": 1, "end": 8, "role": "root"}],
                "etymon_id": "ETY_ROOT_043",
                "blind_cog_id": "COG_0043",
                "badges": [],
            }
        ],
        "L01": [
            {
                "form_id": "F_L01_CONCEPT_043_citation",
                "node_id": "L01",
                "is_leaf": True,
                "form": "i⁴⁵ka⁵⁵pe³¹",
                "stress_marked_form": "ˈi⁴⁵ka⁵⁵pe³¹",
                "tokens": ["i", "⁴⁵", "k", "a", "⁵⁵", "p", "e", "³¹"],
                "stressed_token_index": 0,
                "slices": [{"start": 1, "end": 8, "role": "root"}],
                "etymon_id": "ETY_ROOT_043",
                "blind_cog_id": "COG_0043",
                "badges": [],
            }
        ],
    }
    fam["derivation_steps"]["CONCEPT_043"] = [
        {
            "branch_id": "N00->N01",
            "event_id": "EV_TONE_43",
            "time_ky": 0.45,
            "tag": "TONE_DRIFT",
            "rule_dsl": "TONE:=⁵⁵ · H: ⁵⁵ > ⁵⁵/³¹ · u n ³⁵ > ũ ³⁵",
            "before_form": "i⁴⁵ga⁵⁵be³¹",
            "after_form": "i⁴⁵ka⁵⁵pe³¹",
            "summary": "Tone drift ⁴⁵ → ⁵⁵ and checked D1 ³³",
            "raw_note": "tone_drift:⁴⁵>⁵⁵",
            "src_form": "i⁴⁵ga⁵⁵be³¹",
            "dst_form": "i⁴⁵ka⁵⁵pe³¹",
            "affects_citation": True,
        }
    ]
    # Add Chao-bearing rule + sample + tone categories on N00->N01 / L01
    fam["branch_rules"].setdefault("N00->N01", []).append(
        {
            "rule_id": "R_TONE_CHAO",
            "step_order": 99,
            "time_ky": 0.5,
            "family": "prosody_tonogenesis",
            "dsl": "TONE:=⁵⁵ · u n ³⁵ > ũ ³⁵",
            "affected": 4,
            "tonogenesis": True,
            "delta": {},
            "classes": [],
            "extension": {
                "firing_count": 1,
                "concept_count": 1,
                "citation_firing_count": 1,
                "citation_concept_count": 1,
                "samples_scope": "citation",
                "paradigm_only": False,
                "samples": [
                    {"concept_id": "CONCEPT_043", "before": "i⁴⁵ga⁵⁵be³¹", "after": "i⁴⁵ka⁵⁵pe³¹"}
                ],
            },
        }
    )
    for n in fam["tree"]["nodes"]:
        if n["id"] == "L01":
            n["tones"] = {"A": "⁵⁵", "B": "⁴⁵", "D1": "³³"}
            n["attested_tone_categories"] = [
                {"category": "A", "chao": "⁵⁵"},
                {"category": "B", "chao": "⁴⁵"},
                {"category": "D1", "chao": "³³", "checked": True},
            ]
    # Add Tab 5 reconstruction entry with Chao tones in forms, rules, forward pred, and borrowings
    fam["reconstructions"] = [
        {
            "submission_id": "run_chao_test",
            "label": "ChaoTestRun",
            "has_eval_report": False,
            "leaf_mapping": [{"blind_id": "B01", "true_id": "L01"}],
            "matched_node_map": {"M00": "N00", "B01": "L01"},
            "true_to_model_node_map": {"N00": "M00", "L01": "B01"},
            "compressed_branch_paths": {"M00->B01": ["N00->N01"]},
            "internal_nodes_order": [
                {
                    "key": "M00|N00",
                    "kind": "matched",
                    "model_node_id": "M00",
                    "true_node_id": "N00",
                    "label": "M00↔N00",
                    "is_root": True,
                }
            ],
            "model_tree": {
                "nodes": [
                    {"id": "M00", "is_root": True, "is_leaf": False, "is_matched": True, "matched_true_id": "N00", "cladogram_x": 0, "y_order": 0},
                    {"id": "B01", "is_root": False, "is_leaf": True, "is_matched": True, "matched_true_id": "L01", "cladogram_x": 1, "y_order": 0},
                ],
                "branches": [
                    {
                        "id": "M00->B01",
                        "parent_id": "M00",
                        "child_id": "B01",
                        "x_start": 0,
                        "x_end": 1,
                        "rule_count": 1,
                        "matched_rule_count": 1,
                        "matched_true_path": ["N00->N01"],
                        "forward_exact_rate": 1.0,
                        "forward_evaluated_count": 1,
                        "r07_findings": [],
                    }
                ],
                "max_cladogram_x": 1,
            },
            "branch_rules": {
                "M00->B01": [
                    {
                        "rule_id": "MR1",
                        "step_order": 1,
                        "dsl": "H: ⁵⁵ > ⁵⁵/³¹",
                        "operation": "tone_split",
                        "affected_count": 1,
                        "matched_true_rule": {
                            "true_branch": "N00->N01",
                            "true_rule_id": "R_TONE_CHAO",
                            "true_dsl": "TONE:=⁵⁵ · u n ³⁵ > ũ ³⁵",
                            "similarity": 0.95,
                        },
                        "examples": [
                            {"concept_id": "CONCEPT_043", "before": "i⁴⁵ga⁵⁵be³¹", "after": "i⁴⁵ka⁵⁵pe³¹"}
                        ],
                    }
                ]
            },
            "concepts": {
                "CONCEPT_043": {
                    "has_exact": True,
                    "node_comparisons": {
                        "M00|N00": {
                            "status": "exact",
                            "gt_form": "i⁴⁵ga⁵⁵be³¹",
                            "gt_tokens": ["i", "⁴⁵", "g", "a", "⁵⁵", "b", "e", "³¹"],
                            "model_form": "i⁴⁵ga⁵⁵be³¹",
                            "model_tokens": ["i", "⁴⁵", "g", "a", "⁵⁵", "b", "e", "³¹"],
                            "oracle_validity": "validated_target",
                        }
                    },
                    "leaf_annotations": {
                        "L01": {
                            "blind_leaf_id": "B01",
                            "forward_pred_form": "i⁴⁵ka⁵⁵pe³¹",
                            "forward_exact": True,
                            "model_cluster_id": "cg_043",
                        }
                    },
                }
            },
            "borrowings_comparison": [
                {
                    "id": "b1",
                    "concept_id": "CONCEPT_043",
                    "blind_leaf_id": "B01",
                    "true_leaf_id": "L01",
                    "surface_form": "i⁴⁵ka⁵⁵pe³¹",
                    "status": "confirmed",
                    "donor": "B02",
                    "verdict": "tp",
                    "gt_is_loan": True,
                }
            ],
            "gt_loans": [
                {
                    "concept_id": "CONCEPT_043",
                    "true_leaf_id": "L01",
                    "blind_leaf_id": "B01",
                    "surface_form": "i⁴⁵ka⁵⁵pe³¹",
                    "donor": "L02",
                }
            ],
            "semantic_shifts_comparison": {"model_shifts": [], "gt_shifts": []},
            "telemetry": {"run_id": "chao-test-run", "finalized": True},
            "scorecard": {"phylogeny": {}, "proto": {}, "rules": {}, "cognacy_morphology": {}, "borrowing": {}},
        }
    ]

    html_text = render_family_inspector_html(fam, antigravity_ui=True)
    _assert_antigravity_token_hygiene(html_text)
    assert ".chao-tone {" in html_text
    assert ".chao-tone-svg {" in html_text
    assert '"JetBrains Mono", "Noto Sans Mono", "DejaVu Sans Mono"' in html_text

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")
    if jsc.is_file():
        import subprocess
        from conlang_cognate_generation.viz.html_renderer import _APP_SCRIPT_JS

        app_p = tmp_path / "app_chao.js"
        pay_p = tmp_path / "pay_chao.json"
        app_p.write_text(_APP_SCRIPT_JS, encoding="utf-8")
        pay_p.write_text(json.dumps(fam, ensure_ascii=False), encoding="utf-8")

        harness = f"""
        const appSrc = read({str(app_p)!r});
        const fam = JSON.parse(read({str(pay_p)!r}));
        new Function(appSrc);

        globalThis.window = globalThis;
        globalThis.addEventListener = function() {{}};
        globalThis.getComputedStyle = function() {{ return {{ getPropertyValue() {{ return '#3b82f6'; }} }}; }};
        globalThis.document = {{
          title: 'Chao Tone JSC Audit',
          readyState: 'complete',
          documentElement: {{ style: {{ setProperty() {{}} }}, getAttribute() {{ return 'dark'; }} }},
          getElementById() {{ return null; }},
          querySelectorAll() {{ return []; }},
          addEventListener() {{}},
        }};
        eval(appSrc.replace(
          "  boot();",
          "  globalThis.__SP_CHAO__ = {{ state, initFamilyDefaults, esc, formatChaoSup, escHtmlWithTones, escSvgWithTones, renderPhyloTab, renderConceptTab, renderParadigmTab, renderOracleTab, renderReconstructionTab }};"
        ));
        const app = globalThis.__SP_CHAO__;
        app.state.families = [fam];
        app.initFamilyDefaults(fam);
        app.state.selectedBranchId = 'N00->N01';
        app.state.selectedNodeId = 'L01';
        app.state.selectedConceptId = 'CONCEPT_043';
        app.state.traceTargetNodeId = 'L01';
        app.state.showTechIds = true;
        app.state.reconSelectedConceptId = 'CONCEPT_043';

        function assertCleanRenderedHtml(label, htmlStr) {{
          // 1. Zero <sup or &lt;sup inside ANY HTML attribute
          const attrRe = /\\b(?:title|aria-label|value|data-[a-z0-9-]+)="([^"]*)"/gi;
          let m;
          while ((m = attrRe.exec(htmlStr)) !== null) {{
            if (m[1].includes('<sup') || m[1].includes('&lt;sup')) {{
              throw new Error(label + ': <sup> leaked into attribute: ' + m[0]);
            }}
          }}
          // 2. Strip tags, <option> bodies, and SVG <title> bodies, then assert zero raw [¹²³⁴⁵] in visible HTML text
          const visible = htmlStr
            .replace(/<option\\b[^>]*>[\\s\\S]*?<\\/option>/gi, '')
            .replace(/<title\\b[^>]*>[\\s\\S]*?<\\/title>/gi, '')
            .replace(/<[^>]+>/g, ' ');
          if (/[¹²³⁴⁵]/.test(visible)) {{
            const hit = visible.match(/.{{0,25}}[¹²³⁴⁵]+.{{0,25}}/);
            throw new Error(label + ': Unconverted raw Chao digit in visible text: ' + (hit ? hit[0] : ''));
          }}
        }}

        const tab1 = app.renderPhyloTab(fam);
        const tab2 = app.renderConceptTab(fam);
        const tab3 = app.renderParadigmTab(fam);
        const tab4 = app.renderOracleTab(fam);
        const tab5 = app.renderReconstructionTab(fam);

        assertCleanRenderedHtml('Tab1', tab1);
        assertCleanRenderedHtml('Tab2', tab2);
        assertCleanRenderedHtml('Tab3', tab3);
        assertCleanRenderedHtml('Tab4', tab4);
        assertCleanRenderedHtml('Tab5', tab5);

        // Exact CONCEPT_043 sequence with ZERO syllable dots
        const expectedN00 = '*i<sup class="chao-tone">45</sup>ga<sup class="chao-tone">55</sup>be<sup class="chao-tone">31</sup>';
        if (!tab2.includes(expectedN00)) {{
          throw new Error('Tab 2 missing exact CONCEPT_043 N00 surface form: ' + expectedN00);
        }}
        if (!tab5.includes(expectedN00)) {{
          throw new Error('Tab 5 missing exact CONCEPT_043 N00 proto-form: ' + expectedN00);
        }}
        // Morpheme chip must contain the exact sequence without syllable dots
        const expectedChip = 'i<sup class="chao-tone">45</sup>ga<sup class="chao-tone">55</sup>be<sup class="chao-tone">31</sup>';
        if (!tab2.includes(expectedChip)) {{
          throw new Error('Tab 2 missing exact CONCEPT_043 morpheme chip: ' + expectedChip);
        }}
        if (tab2.includes('i<sup class="chao-tone">45</sup>·ga') || tab2.includes('i<sup class="chao-tone">45</sup>.ga')) {{
          throw new Error('Tab 2 unexpectedly inserted syllable dots!');
        }}

        // Verify rule DSL, samples, and tone category badges in Tab 1
        for (const marker of [
          'TONE:=<sup class="chao-tone">55</sup>',
          'u n <sup class="chao-tone">35</sup> &gt; ũ <sup class="chao-tone">35</sup>',
          'B <sup class="chao-tone">45</sup>',
          'D1 <sup class="chao-tone">33</sup>',
        ]) {{
          if (!tab1.includes(marker)) throw new Error('Tab 1 missing Chao marker: ' + marker);
        }}

        // Verify XSS + Chao combination escapes script/img cleanly
        const xssOut = app.escHtmlWithTones('<img src=x onerror=alert(1)>⁴⁵');
        if (xssOut !== '&lt;img src=x onerror=alert(1)&gt;<sup class="chao-tone">45</sup>') {{
          throw new Error('Unexpected XSS+Chao output: ' + xssOut);
        }}

        // Verify SVG helper produces balanced <tspan> elements
        const svgOut = app.escSvgWithTones('*i⁴⁵ga⁵⁵be³¹');
        const openT = (svgOut.match(/<tspan\\b/g) || []).length;
        const closeT = (svgOut.match(/<\\/tspan>/g) || []).length;
        if (openT !== closeT || !svgOut.includes('<tspan class="chao-tone-svg" dy="-0.36em">45</tspan>')) {{
          throw new Error('Unbalanced or malformed SVG Chao output: ' + svgOut);
        }}

        print('OK_CHAO_JSC_AUDIT');
        """
        res = subprocess.run([str(jsc), "-e", harness], capture_output=True, text=True)
        assert res.returncode == 0, f"JSC Chao audit failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        assert "OK_CHAO_JSC_AUDIT" in res.stdout








