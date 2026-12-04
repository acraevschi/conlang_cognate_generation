"""Deterministic Common-Random-Numbers (CRN) RNG hierarchy for SynthPhylo.

Every simulation subsystem and phylogenetic branch receives an independent
``numpy.random.Generator`` backed by ``PCG64`` whose ``SeedSequence`` is
derived from ``(master_seed, subsystem, branch_id, subkey)`` via length-prefixed
SHA-256 integer words. Because stream derivation is stateless and completely
independent of call order, enabling, disabling, or re-parameterizing one
subsystem (such as ``borrowing`` or ``noise``) never perturbs draws in
``tree``, ``proto_lexicon``, ``sound_change``, or any other subsystem.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Final

import numpy as np

_DOMAIN_TAG: Final[str] = "synthphylo-crn-v1"
_HASH_UINT32_WORDS: Final[int] = 8  # Full 256-bit SHA-256 digest as 8 uint32 words.

CANONICAL_SUBSYSTEMS: Final[frozenset[str]] = frozenset(
    {
        "tree",
        "geography",
        "priors",
        "proto_lexicon",
        "phonology",
        "sound_change",
        "prosody",
        "morphology",
        "lexical_replacement",
        "borrowing",
        "noise",
        "oracle",
    }
)


def _validate_component(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _encode_key_parts(parts: tuple[str, ...]) -> bytes:
    """Encode hierarchical path components with unambiguous length prefixes."""
    chunks: list[bytes] = []
    for part in parts:
        raw = part.encode("utf-8")
        chunks.append(struct.pack(">I", len(raw)))
        chunks.append(raw)
    return b"".join(chunks)


def derive_sha256_words(
    subsystem: str,
    branch_id: str | None = None,
    subkey: str | None = None,
    *,
    extra_parts: tuple[str, ...] = (),
) -> tuple[int, ...]:
    """Deterministically map ``(subsystem, branch_id, subkey)`` to 8 uint32 words."""
    sub = _validate_component("subsystem", subsystem)
    parts: list[str] = [_DOMAIN_TAG, sub]
    parts.append("" if branch_id is None else _validate_component("branch_id", branch_id))
    parts.append("" if subkey is None else _validate_component("subkey", subkey))
    for idx, extra in enumerate(extra_parts):
        parts.append(_validate_component(f"extra_parts[{idx}]", extra))
    digest = hashlib.sha256(_encode_key_parts(tuple(parts))).digest()
    return struct.unpack(f">{_HASH_UINT32_WORDS}I", digest)


@dataclass(frozen=True, slots=True)
class SeedHierarchy:
    """Stateless, order-independent Common-Random-Numbers stream factory."""

    master_seed: int

    def __post_init__(self) -> None:
        if isinstance(self.master_seed, bool) or not isinstance(self.master_seed, int):
            raise TypeError(
                f"master_seed must be a non-negative int, got {type(self.master_seed).__name__}"
            )
        if self.master_seed < 0:
            raise ValueError(f"master_seed must be non-negative, got {self.master_seed}")

    def seed_sequence(
        self,
        subsystem: str,
        branch_id: str | None = None,
        subkey: str | None = None,
        *,
        extra_parts: tuple[str, ...] = (),
    ) -> np.random.SeedSequence:
        """Return a deterministic ``SeedSequence`` for ``(subsystem, branch_id, subkey)``."""
        spawn_key = derive_sha256_words(
            subsystem,
            branch_id,
            subkey,
            extra_parts=extra_parts,
        )
        return np.random.SeedSequence(entropy=self.master_seed, spawn_key=spawn_key)

    def generator(
        self,
        subsystem: str,
        branch_id: str | None = None,
        subkey: str | None = None,
        *,
        extra_parts: tuple[str, ...] = (),
    ) -> np.random.Generator:
        """Return a fresh ``PCG64``-backed ``np.random.Generator`` for this key."""
        seq = self.seed_sequence(
            subsystem,
            branch_id,
            subkey,
            extra_parts=extra_parts,
        )
        return np.random.Generator(np.random.PCG64(seq))

    def branch_generator(
        self,
        subsystem: str,
        branch_id: str,
        subkey: str | None = None,
    ) -> np.random.Generator:
        """Convenience accessor for branch-scoped simulation streams."""
        validated_branch = _validate_component("branch_id", branch_id)
        return self.generator(subsystem, branch_id=validated_branch, subkey=subkey)

    def child_seed(
        self,
        subsystem: str,
        branch_id: str | None = None,
        subkey: str | None = None,
        *,
        extra_parts: tuple[str, ...] = (),
    ) -> int:
        """Return a deterministic unsigned 64-bit integer seed for this key."""
        seq = self.seed_sequence(
            subsystem,
            branch_id,
            subkey,
            extra_parts=extra_parts,
        )
        words = seq.generate_state(2, dtype=np.uint32)
        return (int(words[0]) << 32) | int(words[1])

    def derive(self, subsystem: str, *path: str) -> np.random.Generator:
        """Return a generator keyed by an arbitrary hierarchical string path."""
        branch_id = path[0] if len(path) >= 1 else None
        subkey = path[1] if len(path) >= 2 else None
        extra_parts = tuple(path[2:]) if len(path) > 2 else ()
        return self.generator(
            subsystem,
            branch_id=branch_id,
            subkey=subkey,
            extra_parts=extra_parts,
        )


__all__ = [
    "CANONICAL_SUBSYSTEMS",
    "SeedHierarchy",
    "derive_sha256_words",
]
