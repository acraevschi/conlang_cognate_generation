"""Interactive language-family inspection & visual walkthrough HTML module."""

from __future__ import annotations

from conlang_cognate_generation.viz.bundle_extractor import (
    INSPECTOR_SCHEMA_VERSION,
    extract_family_view_payload,
    extract_multi_family_payload,
    parse_newick_tree,
)
from conlang_cognate_generation.viz.html_renderer import (
    TAILWIND_SCRIPT_URL,
    render_family_inspector_html,
    write_family_inspector,
)
from conlang_cognate_generation.viz.qr_svg import (
    encode_qr_matrix,
    render_qr_svg,
)
from conlang_cognate_generation.viz.reconstruction_extractor import (
    extract_reconstruction_payload,
    load_submission_artifacts,
    parse_submission_spec,
)
from conlang_cognate_generation.viz.walkthrough_generator import get_part2_chapters
from conlang_cognate_generation.viz.walkthrough_harness import get_part1_chapters
from conlang_cognate_generation.viz.walkthrough_shell import (
    DEFAULT_PUBLIC_WALKTHROUGH_URL,
    render_walkthrough_html,
    write_walkthrough_html,
)

__all__ = [
    "DEFAULT_PUBLIC_WALKTHROUGH_URL",
    "INSPECTOR_SCHEMA_VERSION",
    "TAILWIND_SCRIPT_URL",
    "encode_qr_matrix",
    "extract_family_view_payload",
    "extract_multi_family_payload",
    "extract_reconstruction_payload",
    "get_part1_chapters",
    "get_part2_chapters",
    "load_submission_artifacts",
    "parse_newick_tree",
    "parse_submission_spec",
    "render_family_inspector_html",
    "render_qr_svg",
    "render_walkthrough_html",
    "write_family_inspector",
    "write_walkthrough_html",
]
