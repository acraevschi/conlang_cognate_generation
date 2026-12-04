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
    assert c10["by_node"]["L01"]["cells"]["gen_sg"]["form"] == "ra³³da³³"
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
