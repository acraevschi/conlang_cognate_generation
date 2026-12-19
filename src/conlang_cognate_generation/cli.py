"""Command-line interface (`synthphylo`) for `conlang_cognate_generation`.

Subcommands
-----------
- ``synthphylo generate``: Run a full root-to-tip synthetic family simulation and
  export a validated CLDF + sidecar + optional WorkbenchPayload bundle.
- ``synthphylo golden-fixture``: Export the curated 18-concept deterministic Golden
  Fixture (``SYNTH_GOLDEN_001``) exercising all 9 diachronic & oracle edge cases.
- ``synthphylo build-priors``: Verify bundled empirical priors (SHA-256 digests and
  zero holdout leaks; default ``--verify-only``) or rebuild from local raw caches
  when ``--rebuild`` is passed.
- ``synthphylo validate-bundle``: Run full programmatic validation (``pycldf``,
  NFC/BIPA/slice hygiene, SHA-256 integrity, Pydantic sidecars, anti-leakage).
- ``synthphylo export-workbench``: Export a zero-dependency ``WorkbenchPayload``
  JSON directly from an existing on-disk SynthPhylo bundle without re-simulating.
- ``synthphylo export-schemas``: Export deterministic JSON Schema files for all
  versioned SynthPhylo Pydantic models.
- ``synthphylo inspect``: Build a self-contained interactive HTML explorer (and
  optional JSON payload) for inspecting one or more SynthPhylo bundles
  language-family by language-family.
- ``synthphylo walkthrough``: Build the unified interactive 2-part visual walkthrough
  (Part I: Unsupervised LLM Harness; Part II: SynthPhylo v0.4 Pipeline) with an
  embedded projector QR code dialog and optional link to the Family Inspector.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from pydantic import ValidationError
import yaml

from conlang_cognate_generation import __version__
from conlang_cognate_generation.export.validator import validate_bundle
from conlang_cognate_generation.export.workbench_adapter import export_workbench_from_bundle
from conlang_cognate_generation.priors.loader import PRIOR_TABLE_FILENAMES, load_bundled_priors
from conlang_cognate_generation.schemas import (
    EvaluationRegime,
    EvaluationView,
    LoanCognacyMode,
    NoiseConfig,
    NoiseLevel,
    PresetName,
    SimulationConfig,
    export_json_schemas,
)

_META_APPENDIX_HEADINGS: frozenset[str] = frozenset(
    {
        "meta_appendix",
        "vowel shifts",
        "most-wanted sound changes",
    }
)


def _load_config_file(path: Path) -> SimulationConfig:
    """Load a ``SimulationConfig`` from a JSON or YAML file."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(text)
    else:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file {path} must decode to a JSON/YAML object")
    return SimulationConfig.model_validate_json(json.dumps(raw))


def _apply_generate_overrides(
    base: SimulationConfig,
    args: argparse.Namespace,
) -> SimulationConfig:
    """Apply explicit CLI flags cleanly onto a base ``SimulationConfig`` with full re-validation."""
    data = base.model_dump(mode="python")
    changed = False

    if args.family_id is not None:
        data["family_id"] = args.family_id
        changed = True
    if args.seed is not None:
        data["seed"] = int(args.seed)
        changed = True
    if args.num_leaves is not None:
        data["tree"] = {**data["tree"], "num_leaves": int(args.num_leaves)}
        changed = True
    if args.num_concepts is not None or args.debug_glosses:
        lex_data = dict(data["lexicon"])
        if args.num_concepts is not None:
            lex_data["num_core_concepts"] = int(args.num_concepts)
        if args.debug_glosses:
            lex_data["debug_glosses"] = True
        data["lexicon"] = lex_data
        changed = True
    if args.export_paradigms is not None:
        data["morphology"] = {**data["morphology"], "export_paradigms": bool(args.export_paradigms)}
        changed = True
    if args.emit_workbench_payload is not None:
        data["emit_workbench_payload"] = bool(args.emit_workbench_payload)
        changed = True
    if args.loan_cognacy_mode is not None:
        data["borrowing"] = {
            **data["borrowing"],
            "loan_cognacy_mode": LoanCognacyMode(args.loan_cognacy_mode),
        }
        changed = True
    if args.noise_level is not None:
        data["noise"] = NoiseConfig.for_level(NoiseLevel(args.noise_level)).model_dump(mode="python")
        changed = True
    if args.adapter_regime is not None or args.adapter_view is not None:
        oracle_data = dict(data["oracle"])
        if args.adapter_regime is not None:
            oracle_data["default_adapter_regime"] = EvaluationRegime(args.adapter_regime)
        if args.adapter_view is not None:
            oracle_data["default_adapter_view"] = EvaluationView(args.adapter_view)
        data["oracle"] = oracle_data
        changed = True

    return SimulationConfig.model_validate(data) if changed else base


def _cmd_generate(args: argparse.Namespace) -> int:
    from conlang_cognate_generation.engine import export_simulation_bundle, simulate_family

    if args.config is not None:
        if args.preset is not None:
            raise ValueError(
                "Cannot combine --config and --preset; specify only one "
                "(or set 'preset' inside the config file)."
            )
        base_config = _load_config_file(Path(args.config))
    else:
        preset_name = args.preset or PresetName.OPEN.value
        preset_kwargs: dict[str, Any] = {}
        if args.seed is not None:
            seed_val = int(args.seed)
            if seed_val < 0:
                raise ValueError(f"seed must be >= 0, got {seed_val}")
            preset_kwargs["seed"] = seed_val
        if args.family_id is not None:
            preset_kwargs["family_id"] = args.family_id
        base_config = SimulationConfig.from_preset(preset_name, **preset_kwargs)

    config = _apply_generate_overrides(base_config, args)
    bundle = simulate_family(config)
    result = export_simulation_bundle(
        bundle,
        args.output_dir,
        emit_workbench_payload=config.emit_workbench_payload,
        export_paradigms=config.morphology.export_paradigms,
        expose_loans_in_cldf=bool(args.expose_loans_in_cldf),
        debug_glosses=config.lexicon.debug_glosses,
        export_schemas=True,
        include_config_snapshot=bool(args.include_config_snapshot),
        adapter_regime=config.oracle.default_adapter_regime,
        adapter_view=config.oracle.default_adapter_view,
        blind_leaf_bundle=bool(args.blind_leaf_bundle),
        include_leaf_phoneme_classes=bool(args.leaf_phoneme_classes),
    )

    summary = {
        "command": "generate",
        "family_id": config.family_id,
        "preset": config.preset.value,
        "seed": config.seed,
        "bundle_root": str(result.bundle_root),
        "blind_leaf_bundle": bool(result.blind_leaf_bundle),
        "num_languages": result.cldf_result.num_languages,
        "num_concepts": result.cldf_result.num_concepts,
        "num_forms": result.cldf_result.num_forms,
        "num_cognate_rows": result.cldf_result.num_cognate_rows,
        "has_paradigms_table": result.cldf_result.has_paradigms_table,
        "has_workbench_payload": result.workbench_result is not None,
        "dataset_sha256": result.cldf_result.dataset_sha256,
        "valid": result.validation_report.ok,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"Generated {config.family_id} (preset={config.preset.value}, seed={config.seed}) "
            f"-> {result.bundle_root} "
            f"[{result.cldf_result.num_languages} leaves, {result.cldf_result.num_concepts} concepts, "
            f"{result.cldf_result.num_forms} forms, sha256={result.cldf_result.dataset_sha256[:12]}]"
        )
    return 0


def _cmd_golden_fixture(args: argparse.Namespace) -> int:
    from conlang_cognate_generation.golden import write_golden_fixture

    result = write_golden_fixture(
        args.output_dir,
        family_id=args.family_id,
        emit_workbench_payload=bool(args.emit_workbench_payload),
        export_paradigms=bool(args.export_paradigms),
        compact_ci=bool(args.compact_ci),
        blind_leaf_bundle=bool(args.blind_leaf_bundle),
        include_leaf_phoneme_classes=bool(args.leaf_phoneme_classes),
    )
    summary = {
        "command": "golden-fixture",
        "family_id": args.family_id,
        "bundle_root": str(result.bundle_root),
        "blind_leaf_bundle": bool(result.blind_leaf_bundle),
        "num_languages": result.cldf_result.num_languages,
        "num_concepts": result.cldf_result.num_concepts,
        "num_forms": result.cldf_result.num_forms,
        "num_cognate_rows": result.cldf_result.num_cognate_rows,
        "has_paradigms_table": result.cldf_result.has_paradigms_table,
        "has_workbench_payload": result.workbench_result is not None,
        "dataset_sha256": result.cldf_result.dataset_sha256,
        "valid": result.validation_report.ok,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"Exported golden fixture {args.family_id} -> {result.bundle_root} "
            f"[{result.cldf_result.num_languages} leaves, {result.cldf_result.num_concepts} concepts, "
            f"{result.cldf_result.num_forms} forms, sha256={result.cldf_result.dataset_sha256[:12]}]"
        )
    return 0


def _verify_priors_holdouts(priors: Any) -> list[str]:
    """Check that bundled priors exclude META_APPENDIX and contain zero declared-holdout leaks."""
    issues: list[str] = []

    # META_APPENDIX is a non-family duplicate appendix and must never appear in macro_families_used.
    # Any clade explicitly declared in held_out_diachronica_clades must also be absent.
    declared_holdout_macros = {
        clade.strip().lower()
        for clade in priors.manifest.held_out_diachronica_clades
        if clade and clade.strip()
    }
    for macro in priors.diachronica.dirichlet_rule_family.macro_families_used:
        macro_low = macro.strip().lower()
        if macro_low in _META_APPENDIX_HEADINGS:
            issues.append(f"Non-family meta-appendix leaked into diachronica macro_families_used: {macro!r}")
        elif macro_low in declared_holdout_macros:
            issues.append(f"Declared holdout clade leaked into diachronica macro_families_used: {macro!r}")

    # Check manifest files completeness.
    for fname in PRIOR_TABLE_FILENAMES:
        if fname not in priors.manifest.prior_table_sha256:
            issues.append(f"priors_manifest.json missing SHA-256 entry for {fname!r}")
    return issues


def _cmd_build_priors(args: argparse.Namespace) -> int:
    if not args.rebuild:
        load_bundled_priors.cache_clear()
        priors = load_bundled_priors(verify_sha256=True)
        holdout_issues = _verify_priors_holdouts(priors)
        payload = {
            "command": "build-priors",
            "mode": "verify-only",
            "status": "verified" if not holdout_issues else "failed",
            "priors_license": priors.manifest.priors_license,
            "bundle_sha256": priors.manifest.bundle_sha256,
            "total_bundle_bytes": priors.manifest.total_bundle_bytes,
            "held_out_datasets": list(priors.manifest.held_out_datasets),
            "held_out_diachronica_clades": list(priors.manifest.held_out_diachronica_clades),
            "holdout_leaks": len(holdout_issues),
            "holdout_issues": holdout_issues,
            "prior_table_sha256": dict(priors.manifest.prior_table_sha256),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if not holdout_issues else 1

    # Rebuild mode: require compiler script and raw/extracted source caches.
    repo_root = Path(__file__).resolve().parents[2]
    compile_script = repo_root / "scripts" / "priors" / "compile_all_priors.py"
    if not compile_script.is_file():
        print(
            f"synthphylo: error: cannot rebuild priors because compiler script was not found at "
            f"{compile_script}. Run with --verify-only to verify the pre-compiled bundled prior tables.",
            file=sys.stderr,
        )
        return 2

    raw_cache_path = Path(args.raw_cache_dir)
    if not raw_cache_path.is_absolute():
        raw_cache_path = repo_root / raw_cache_path
    default_raw = repo_root / ".cache" / "raw_sources"
    default_extracted = repo_root / ".cache" / "extracted_sources"
    default_extractions = repo_root / ".cache" / "diachronica_extractions"

    if args.raw_cache_dir != ".cache/raw_priors":
        has_cache = raw_cache_path.is_dir()
    else:
        has_cache = raw_cache_path.is_dir() or (
            default_raw.is_dir() and default_extracted.is_dir() and default_extractions.is_dir()
        )
    if not has_cache:
        print(
            f"synthphylo: error: raw/extracted prior source caches not found (checked {raw_cache_path} "
            f"and {default_raw}). Populate raw caches first (see scripts/priors/fetch_raw_sources.py) "
            "or run `synthphylo build-priors --verify-only` to verify bundled priors.",
            file=sys.stderr,
        )
        return 2

    from conlang_cognate_generation.priors.loader import (
        _extracted_cache_matches_holdouts,
        _parse_csv_holdout_arg,
    )

    env = dict(os.environ)
    env["SYNTHPHYLO_RAW_CACHE_DIR"] = str(raw_cache_path)
    req_clades = _parse_csv_holdout_arg(args.holdout_clades)
    req_datasets = _parse_csv_holdout_arg(args.holdout_datasets)
    holdout_args: list[str] = []
    if req_clades:
        holdout_args.extend(["--holdout-clades", ",".join(req_clades)])
    if req_datasets:
        holdout_args.extend(["--holdout-datasets", ",".join(req_datasets)])

    extract_script = repo_root / "scripts" / "priors" / "extract_lexibank_and_open_priors.py"
    needs_extract = bool(holdout_args) or not _extracted_cache_matches_holdouts(
        default_extracted,
        holdout_datasets=req_datasets,
        holdout_clades=req_clades,
    )
    if needs_extract and extract_script.is_file():
        ext_proc = subprocess.run(
            [sys.executable, str(extract_script), *holdout_args],
            cwd=str(repo_root),
            env=env,
            check=False,
        )
        if ext_proc.returncode != 0:
            return int(ext_proc.returncode)

    cmd = [sys.executable, str(compile_script), *holdout_args]
    proc = subprocess.run(cmd, cwd=str(repo_root), env=env, check=False)
    if proc.returncode != 0:
        return int(proc.returncode)

    load_bundled_priors.cache_clear()
    priors = load_bundled_priors(verify_sha256=True)
    print(
        json.dumps(
            {
                "command": "build-priors",
                "mode": "rebuild",
                "status": "rebuilt_and_verified",
                "bundle_sha256": priors.manifest.bundle_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_validate_bundle(args: argparse.Namespace) -> int:
    report = validate_bundle(
        args.bundle_dir,
        strict_dir_name=bool(args.strict_dir_name),
        require_truth=not bool(args.allow_blind_only),
    )
    passed = report.ok and (not args.strict_warnings or len(report.warnings) == 0)

    if args.json:
        print(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        status = "VALID" if passed else "INVALID"
        print(
            f"[{status}] {report.bundle_dir} "
            f"(family_id={report.family_id}, languages={report.num_languages}, "
            f"concepts={report.num_concepts}, forms={report.num_forms}, "
            f"cognates={report.num_cognate_rows}, errors={len(report.errors)}, "
            f"warnings={len(report.warnings)})"
        )
        for err in report.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        for warn in report.warnings:
            print(f"  WARNING: {warn}", file=sys.stderr)

    return 0 if passed else 1


def _cmd_export_workbench(args: argparse.Namespace) -> int:
    result = export_workbench_from_bundle(
        args.bundle_dir,
        output_path=args.output,
        regime=EvaluationRegime(args.regime),
        view=EvaluationView(args.view),
        include_targets=bool(args.include_targets),
        exclude_flagged_loans=bool(args.exclude_flagged_loans),
        compact=bool(args.compact),
    )
    summary = {
        "command": "export-workbench",
        "family_id": result.family_id,
        "payload_path": str(result.payload_path),
        "regime": result.regime.value,
        "view": result.view.value,
        "num_lexicons": result.num_lexicons,
        "num_concepts": result.num_concepts,
        "num_leaf_forms": result.num_leaf_forms,
        "num_historical_bindings": result.num_historical_bindings,
        "num_validated_forms": result.num_validated_forms,
        "num_underdetermined_forms": result.num_underdetermined_forms,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"Exported WorkbenchPayload for {result.family_id} -> {result.payload_path} "
            f"[{result.num_lexicons} lexicons, {result.num_concepts} concepts, "
            f"{result.num_leaf_forms} leaf forms, {result.num_historical_bindings} bindings]"
        )
    return 0


def _cmd_export_schemas(args: argparse.Namespace) -> int:
    written = export_json_schemas(args.output_dir)
    if args.json:
        print(
            json.dumps(
                {name: str(path) for name, path in sorted(written.items())},
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for name, path in sorted(written.items()):
            print(f"{name}: {path}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from conlang_cognate_generation.viz import (
        extract_multi_family_payload,
        render_family_inspector_html,
    )

    payload = extract_multi_family_payload(
        args.bundle_dirs,
        submissions=args.submission or None,
    )
    html_str = render_family_inspector_html(
        payload,
        title=args.title,
        antigravity_ui=bool(args.antigravity_ui),
        walkthrough_href=args.walkthrough_href,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_str, encoding="utf-8")

    exported_json: str | None = None
    if args.export_json is not None:
        json_path = Path(args.export_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        exported_json = str(json_path)

    family_ids = [f["family_id"] for f in payload["families"]]
    submissions_attached = sum(len(f.get("reconstructions") or ()) for f in payload["families"])
    summary = {
        "command": "inspect",
        "families": family_ids,
        "num_families": len(family_ids),
        "submissions_attached": submissions_attached,
        "output_html": str(out_path),
        "html_bytes": out_path.stat().st_size,
        "export_json": exported_json,
        "antigravity_ui": bool(args.antigravity_ui),
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        sub_note = f", {submissions_attached} reconstruction(s)" if submissions_attached else ""
        print(
            f"Wrote interactive inspector ({len(family_ids)} families: {', '.join(family_ids)}{sub_note}) "
            f"-> {out_path} ({out_path.stat().st_size:,} bytes)"
        )
    return 0


def _cmd_walkthrough(args: argparse.Namespace) -> int:
    from conlang_cognate_generation.viz import (
        get_part1_chapters,
        get_part2_chapters,
        write_walkthrough_html,
    )

    inspector_href: str | None = None if args.no_inspector_link else (args.inspector_href or None)
    out_path = write_walkthrough_html(
        args.output,
        title=args.title,
        public_url=args.public_url,
        inspector_href=inspector_href,
        default_part=args.default_part,
        antigravity_ui=bool(args.antigravity_ui),
    )
    summary = {
        "command": "walkthrough",
        "output_html": str(out_path),
        "html_bytes": out_path.stat().st_size,
        "public_url": args.public_url,
        "inspector_href": inspector_href,
        "default_part": args.default_part,
        "antigravity_ui": bool(args.antigravity_ui),
        "part1_chapters": len(get_part1_chapters()),
        "part2_chapters": len(get_part2_chapters()),
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"Wrote interactive walkthrough (Part I: {summary['part1_chapters']} chapters, "
            f"Part II: {summary['part2_chapters']} chapters) -> {out_path} ({summary['html_bytes']:,} bytes)"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser for `synthphylo`."""
    parser = argparse.ArgumentParser(
        prog="synthphylo",
        description=(
            "Standalone de-contaminated root-to-tip synthetic phylogenetic "
            "data generator for historical linguistics."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<subcommand>")

    # 1. generate
    p_gen = subparsers.add_parser(
        "generate",
        help="Simulate a synthetic language family and export a validated CLDF + sidecar bundle.",
    )
    p_gen.add_argument(
        "--output-dir",
        required=True,
        help="Parent output directory; bundle is written to <output-dir>/<family_id>.",
    )
    p_gen.add_argument("--family-id", default=None, help="Override opaque family_id / dataset_id.")
    p_gen.add_argument("--seed", type=int, default=None, help="Override master integer PRNG seed.")
    p_gen.add_argument(
        "--preset",
        choices=[p.value for p in PresetName],
        default=None,
        help="Built-in typological preset (defaults to 'open' when --config is omitted).",
    )
    p_gen.add_argument(
        "--config",
        default=None,
        help="Path to a JSON or YAML SimulationConfig file (CLI flags override file fields).",
    )
    p_gen.add_argument("--num-leaves", type=int, default=None, help="Override leaf language count.")
    p_gen.add_argument("--num-concepts", type=int, default=None, help="Override core concept count.")
    p_gen.add_argument(
        "--export-paradigms",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable exporting observed leaf paradigms into cldf/paradigms.csv.",
    )
    p_gen.add_argument(
        "--emit-workbench-payload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit zero-dependency workbench/<family_id>.payload.json alongside CLDF.",
    )
    p_gen.add_argument(
        "--loan-cognacy-mode",
        choices=[m.value for m in LoanCognacyMode],
        default=None,
        help="Override loan cognacy assignment policy.",
    )
    p_gen.add_argument(
        "--noise-level",
        choices=[n.value for n in NoiseLevel],
        default=None,
        help="Override leaf/diffusion micro-noise preset.",
    )
    p_gen.add_argument(
        "--debug-glosses",
        action="store_true",
        default=False,
        help="Emit human-readable debug glosses in ParameterTable.Name (off in blind mode).",
    )
    p_gen.add_argument(
        "--expose-loans-in-cldf",
        action="store_true",
        default=False,
        help="Populate FormTable.Loan with ground-truth borrowing flags (False in blind mode).",
    )
    p_gen.add_argument(
        "--include-config-snapshot",
        action="store_true",
        default=False,
        help="Embed full SimulationConfig in generation_manifest.json (off in blind mode).",
    )
    p_gen.add_argument(
        "--adapter-regime",
        choices=[r.value for r in EvaluationRegime],
        default=None,
        help="Override evaluation regime for WorkbenchPayload historical target validity.",
    )
    p_gen.add_argument(
        "--adapter-view",
        choices=[v.value for v in EvaluationView],
        default=None,
        help="Override token evaluation view for WorkbenchPayload historical target validity.",
    )
    p_gen.add_argument(
        "--blind-leaf-bundle",
        action="store_true",
        default=False,
        help=(
            "Export physically isolated zero-leakage two-directory layout "
            "(<bundle>/solver_input/ + <bundle>/truth/) with shuffled leaf IDs."
        ),
    )
    p_gen.add_argument(
        "--leaf-phoneme-classes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When --blind-leaf-bundle is set, emit solver_input/leaf_phoneme_classes.json "
            "compiled strictly from leaf-attested tokens (default: enabled)."
        ),
    )
    p_gen.add_argument("--json", action="store_true", default=False, help="Emit JSON summary.")
    p_gen.set_defaults(func=_cmd_generate)

    # 2. golden-fixture
    p_gold = subparsers.add_parser(
        "golden-fixture",
        help="Export the curated 18-concept deterministic Golden Fixture (SYNTH_GOLDEN_001).",
    )
    p_gold.add_argument(
        "--output-dir",
        required=True,
        help="Parent output directory; golden bundle is written to <output-dir>/<family_id>.",
    )
    p_gold.add_argument(
        "--family-id",
        default="SYNTH_GOLDEN_001",
        help="Family/dataset identifier (default: SYNTH_GOLDEN_001).",
    )
    p_gold.add_argument(
        "--emit-workbench-payload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit workbench/<family_id>.payload.json (default: enabled).",
    )
    p_gold.add_argument(
        "--export-paradigms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export cldf/paradigms.csv (default: enabled).",
    )
    p_gold.add_argument(
        "--compact-ci",
        action="store_true",
        default=False,
        help=(
            "Emit a compact CI-friendly bundle (< 350 KB) with compact JSON, no schemas, "
            "export_paradigms=False, and minimal derivation_traces/paradigms truth files."
        ),
    )
    p_gold.add_argument(
        "--blind-leaf-bundle",
        action="store_true",
        default=False,
        help="Export physically isolated zero-leakage layout (<bundle>/solver_input/ + <bundle>/truth/).",
    )
    p_gold.add_argument(
        "--leaf-phoneme-classes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --blind-leaf-bundle is set, emit solver_input/leaf_phoneme_classes.json (default: enabled).",
    )
    p_gold.add_argument("--json", action="store_true", default=False, help="Emit JSON summary.")
    p_gold.set_defaults(func=_cmd_golden_fixture)

    # 3. build-priors
    p_priors = subparsers.add_parser(
        "build-priors",
        help="Verify bundled empirical priors (default) or rebuild from local raw source caches.",
    )
    priors_mode = p_priors.add_mutually_exclusive_group()
    priors_mode.add_argument(
        "--verify-only",
        action="store_true",
        default=False,
        help="Verify bundled prior SHA-256 digests and holdout isolation without rebuilding.",
    )
    priors_mode.add_argument(
        "--rebuild",
        action="store_true",
        default=False,
        help="Recompile bundled priors from local raw/extracted caches via scripts/priors/compile_all_priors.py.",
    )
    p_priors.add_argument(
        "--raw-cache-dir",
        default=".cache/raw_priors",
        help="Path to raw prior cache directory (checked and forwarded via SYNTHPHYLO_RAW_CACHE_DIR with --rebuild).",
    )
    p_priors.add_argument(
        "--holdout-clades",
        default="",
        help=(
            "Optional comma-separated real-language clades to exclude during --rebuild "
            "(default: empty = full cross-linguistic coverage)."
        ),
    )
    p_priors.add_argument(
        "--holdout-datasets",
        default="",
        help=(
            "Optional comma-separated Lexibank dataset names to exclude during --rebuild "
            "(default: empty = full cross-linguistic coverage)."
        ),
    )
    p_priors.set_defaults(func=_cmd_build_priors)

    # 4. validate-bundle
    p_val = subparsers.add_parser(
        "validate-bundle",
        help="Programmatically validate an exported SynthPhylo dataset bundle.",
    )
    p_val.add_argument("bundle_dir", help="Path to the exported <family_id> bundle directory.")
    p_val.add_argument(
        "--strict-warnings",
        action="store_true",
        default=False,
        help="Treat validation warnings as failures (non-zero exit code).",
    )
    p_val.add_argument(
        "--strict-dir-name",
        action="store_true",
        default=False,
        help="Require bundle directory basename to equal manifest.family_id.",
    )
    p_val.add_argument(
        "--allow-blind-only",
        action="store_true",
        default=False,
        help="Allow blind-only bundles without truth/ sidecars (sets require_truth=False).",
    )
    p_val.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print structured JSON BundleValidationReport.",
    )
    p_val.set_defaults(func=_cmd_validate_bundle)

    # 5. export-workbench
    p_wb = subparsers.add_parser(
        "export-workbench",
        help="Export a WorkbenchPayload JSON directly from an existing on-disk SynthPhylo bundle.",
    )
    p_wb.add_argument("bundle_dir", help="Path to the exported <family_id> bundle directory.")
    p_wb.add_argument(
        "--output",
        default=None,
        help="Optional output path (defaults to <bundle_dir>/workbench/<family_id>.payload.json).",
    )
    p_wb.add_argument(
        "--regime",
        choices=[r.value for r in EvaluationRegime],
        default=EvaluationRegime.BLIND_SUBTREE_ONLY.value,
        help="Evaluation regime for historical target validity (default: blind_observed__subtree_only).",
    )
    p_wb.add_argument(
        "--view",
        choices=[v.value for v in EvaluationView],
        default=EvaluationView.RAW_TOKENS.value,
        help="Token evaluation view for historical target validity (default: raw_tokens).",
    )
    p_wb.add_argument(
        "--include-targets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include historical_form_bindings from truth/proto_lexicons.json if present (default: enabled).",
    )
    p_wb.add_argument(
        "--exclude-flagged-loans",
        action="store_true",
        default=False,
        help="Exclude FormTable rows flagged Loan=true from leaf lexicons.",
    )
    p_wb.add_argument(
        "--compact",
        action="store_true",
        default=False,
        help="Serialize WorkbenchPayload JSON without indentation.",
    )
    p_wb.add_argument("--json", action="store_true", default=False, help="Emit JSON summary.")
    p_wb.set_defaults(func=_cmd_export_workbench)

    # 6. export-schemas
    p_sch = subparsers.add_parser(
        "export-schemas",
        help="Export deterministic JSON Schema files for all versioned SynthPhylo models.",
    )
    p_sch.add_argument(
        "--output-dir",
        required=True,
        help="Directory where *.schema.json files will be written.",
    )
    p_sch.add_argument("--json", action="store_true", default=False, help="Emit JSON path map.")
    p_sch.set_defaults(func=_cmd_export_schemas)

    # 6. inspect
    p_insp = subparsers.add_parser(
        "inspect",
        help="Build a self-contained interactive HTML explorer for one or more SynthPhylo bundles.",
    )
    p_insp.add_argument(
        "bundle_dirs",
        nargs="+",
        help="One or more exported <family_id> bundle directories to include in the explorer.",
    )
    p_insp.add_argument(
        "--output",
        required=True,
        help="Output HTML file path for the interactive language family inspector.",
    )
    p_insp.add_argument(
        "--submission",
        action="append",
        default=[],
        metavar="[FAMILY_OR_LABEL=]PATH",
        help=(
            "Optional solver run directory or synthphylo_submission.json path to attach "
            "for side-by-side comparative reconstruction inspection (repeatable; auto-matched "
            "by dataset_id == family_id, positional 1:1 fallback, or FAMILY_ID=PATH / LABEL=PATH)."
        ),
    )
    p_insp.add_argument(
        "--export-json",
        default=None,
        help="Optional path to also write the extracted multi-family JSON payload.",
    )
    p_insp.add_argument(
        "--antigravity-ui",
        action="store_true",
        default=False,
        help="Render strictly for Antigravity UI side-pane (zero standalone theme fallback injection).",
    )
    p_insp.add_argument(
        "--title",
        default="SynthPhylo Language Family Inspector",
        help="Document title for the HTML inspector.",
    )
    p_insp.add_argument(
        "--walkthrough-href",
        default=None,
        help="Optional back-link URL to the unified visual walkthrough page (e.g. './').",
    )
    p_insp.add_argument("--json", action="store_true", default=False, help="Emit JSON summary.")
    p_insp.set_defaults(func=_cmd_inspect)

    # 7. walkthrough
    p_wt = subparsers.add_parser(
        "walkthrough",
        help="Build the unified 2-part interactive visual walkthrough (LLM Harness + SynthPhylo v0.4).",
    )
    p_wt.add_argument(
        "--output",
        required=True,
        help="Output HTML file path for the unified visual walkthrough.",
    )
    p_wt.add_argument(
        "--public-url",
        default="https://acraevschi.github.io/conlang_cognate_generation/",
        help="Public HTTPS URL encoded into the scannable projector QR code modal.",
    )
    p_wt.add_argument(
        "--inspector-href",
        default="inspector.html",
        help="Relative or absolute link to the 8-Family Inspector (default: inspector.html).",
    )
    p_wt.add_argument(
        "--no-inspector-link",
        action="store_true",
        default=False,
        help="Omit the external Family Inspector link (for standalone single-file embeds).",
    )
    p_wt.add_argument(
        "--default-part",
        choices=["part-1", "part-2"],
        default="part-1",
        help="Default walkthrough tab shown when no URL hash is supplied (default: part-1).",
    )
    p_wt.add_argument(
        "--antigravity-ui",
        action="store_true",
        default=False,
        help="Render strictly for Antigravity UI side-pane (zero standalone theme fallback injection).",
    )
    p_wt.add_argument(
        "--title",
        default="Comparative Reconstruction & SynthPhylo v0.4 — Interactive Visual Walkthrough",
        help="Document title for the unified walkthrough page.",
    )
    p_wt.add_argument("--json", action="store_true", default=False, help="Emit JSON summary.")
    p_wt.set_defaults(func=_cmd_walkthrough)

    return parser


def _format_validation_error(exc: ValidationError) -> str:
    """Format a Pydantic ``ValidationError`` into a concise, actionable CLI message."""
    parts: list[str] = []
    for err in exc.errors()[:4]:
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = str(err.get("msg", "validation failed"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    extra = len(exc.errors()) - len(parts)
    suffix = f" (+{extra} more)" if extra > 0 else ""
    return "; ".join(parts) + suffix


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning an integer exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except ValidationError as exc:
        print(f"synthphylo: error: invalid configuration: {_format_validation_error(exc)}", file=sys.stderr)
        return 2
    except (ValueError, yaml.YAMLError, json.JSONDecodeError) as exc:
        print(f"synthphylo: error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, OSError) as exc:
        print(f"synthphylo: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
