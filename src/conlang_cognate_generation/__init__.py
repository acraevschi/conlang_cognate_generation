"""SynthPhylo (`conlang_cognate_generation`): synthetic phylogenetic linguistic data generator."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas import (
    BlindSolverManifest,
    GenerationManifest,
    IdentifiabilityOracleFile,
    PhonemeClassFile,
    SimulationConfig,
    WordForm,
    export_json_schemas,
)

if TYPE_CHECKING:
    from conlang_cognate_generation.engine import (
        ExportedBundleResult,
        SimulationBundleData,
        export_simulation_bundle,
        simulate_family,
        write_bundle_to_dir,
    )
    from conlang_cognate_generation.export import (
        BlindSolverCLDFExportResult,
        BundleValidationReport,
        ZeroLeakageAuditReport,
        validate_bundle,
        verify_zero_leakage_bundle,
        write_blind_solver_cldf,
    )
    from conlang_cognate_generation.golden import (
        build_golden_fixture_bundle,
        write_golden_fixture,
    )
    from conlang_cognate_generation.oracle import compute_identifiability_oracle
    from conlang_cognate_generation.priors import load_bundled_priors
    from conlang_cognate_generation.viz import (
        extract_family_view_payload,
        extract_multi_family_payload,
        render_family_inspector_html,
        write_family_inspector,
    )

__version__ = "0.4.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BlindSolverCLDFExportResult": ("conlang_cognate_generation.export.cldf_writer", "BlindSolverCLDFExportResult"),
    "BundleValidationReport": ("conlang_cognate_generation.export.validator", "BundleValidationReport"),
    "ExportedBundleResult": ("conlang_cognate_generation.engine", "ExportedBundleResult"),
    "SimulationBundleData": ("conlang_cognate_generation.engine", "SimulationBundleData"),
    "ZeroLeakageAuditReport": ("conlang_cognate_generation.export.cldf_writer", "ZeroLeakageAuditReport"),
    "build_golden_fixture_bundle": ("conlang_cognate_generation.golden", "build_golden_fixture_bundle"),
    "compute_identifiability_oracle": ("conlang_cognate_generation.oracle", "compute_identifiability_oracle"),
    "export_simulation_bundle": ("conlang_cognate_generation.engine", "export_simulation_bundle"),
    "extract_family_view_payload": ("conlang_cognate_generation.viz", "extract_family_view_payload"),
    "extract_multi_family_payload": ("conlang_cognate_generation.viz", "extract_multi_family_payload"),
    "load_bundled_priors": ("conlang_cognate_generation.priors.loader", "load_bundled_priors"),
    "render_family_inspector_html": ("conlang_cognate_generation.viz", "render_family_inspector_html"),
    "simulate_family": ("conlang_cognate_generation.engine", "simulate_family"),
    "validate_bundle": ("conlang_cognate_generation.export.validator", "validate_bundle"),
    "verify_zero_leakage_bundle": ("conlang_cognate_generation.export.cldf_writer", "verify_zero_leakage_bundle"),
    "write_blind_solver_cldf": ("conlang_cognate_generation.export.cldf_writer", "write_blind_solver_cldf"),
    "write_bundle_to_dir": ("conlang_cognate_generation.engine", "write_bundle_to_dir"),
    "write_family_inspector": ("conlang_cognate_generation.viz", "write_family_inspector"),
    "write_golden_fixture": ("conlang_cognate_generation.golden", "write_golden_fixture"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "BlindSolverCLDFExportResult",
    "BlindSolverManifest",
    "BundleValidationReport",
    "ExportedBundleResult",
    "GenerationManifest",
    "IdentifiabilityOracleFile",
    "PhonemeClassFile",
    "SeedHierarchy",
    "SimulationBundleData",
    "SimulationConfig",
    "WordForm",
    "ZeroLeakageAuditReport",
    "__version__",
    "build_golden_fixture_bundle",
    "compute_identifiability_oracle",
    "export_json_schemas",
    "export_simulation_bundle",
    "extract_family_view_payload",
    "extract_multi_family_payload",
    "load_bundled_priors",
    "render_family_inspector_html",
    "simulate_family",
    "validate_bundle",
    "verify_zero_leakage_bundle",
    "write_blind_solver_cldf",
    "write_bundle_to_dir",
    "write_family_inspector",
    "write_golden_fixture",
]
