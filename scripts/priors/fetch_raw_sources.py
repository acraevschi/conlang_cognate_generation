#!/usr/bin/env python3
"""Fetch open diachronic and typological raw sources into .cache/raw_sources/."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / ".cache" / "raw_sources"

SOURCES: dict[str, dict[str, str]] = {
    "diachronica/diachronica-data-1.csv": {
        "url": "https://chridd.nfshost.com/files/diachronica-data-1.csv",
        "license": "CC BY-NC-SA 3.0",
        "source_name": "Index Diachronica (chridd CSV export)",
    },
    "diachronica/index-diachronica.tex": {
        "url": "https://chridd.nfshost.com/diachronica/index-diachronica.tex",
        "license": "CC BY-NC-SA 3.0",
        "source_name": "Index Diachronica (chridd LaTeX source)",
    },
    "bdproto/bdproto.csv": {
        "url": "https://raw.githubusercontent.com/bdproto/bdproto/master/bdproto.csv",
        "license": "CC BY-SA 4.0",
        "source_name": "BDPROTO v1.1 inventories",
    },
    "bdproto/bdproto_metadata.csv": {
        "url": "https://raw.githubusercontent.com/bdproto/bdproto/master/src/BDPROTO%20metadata%20-%20bdproto_metadata.csv",
        "license": "CC BY-SA 4.0",
        "source_name": "BDPROTO metadata",
    },
    "phoible/values.csv": {
        "url": "https://raw.githubusercontent.com/cldf-datasets/phoible/master/cldf/values.csv",
        "license": "CC BY 4.0 (cldf-datasets/phoible; upstream phoible/dev CC BY-SA 3.0)",
        "source_name": "PHOIBLE 2.0 CLDF values",
    },
    "phoible/parameters.csv": {
        "url": "https://raw.githubusercontent.com/cldf-datasets/phoible/master/cldf/parameters.csv",
        "license": "CC BY 4.0",
        "source_name": "PHOIBLE 2.0 CLDF parameters",
    },
    "phoible/languages.csv": {
        "url": "https://raw.githubusercontent.com/cldf-datasets/phoible/master/cldf/languages.csv",
        "license": "CC BY 4.0",
        "source_name": "PHOIBLE 2.0 CLDF languages",
    },
    "phoible/inventories.csv": {
        "url": "https://raw.githubusercontent.com/cldf-datasets/phoible/master/cldf/inventories.csv",
        "license": "CC BY 4.0",
        "source_name": "PHOIBLE 2.0 CLDF inventories",
    },
    "tono_db/Tonogenesis_Database.csv": {
        "url": "https://raw.githubusercontent.com/bambooforest/tono_db/main/data/Tonogenesis%20-%20Database.csv",
        "license": "CC BY 4.0",
        "source_name": "Database of Tonogenetic Events (tono_db)",
    },
    "tono_db/Tonogenesis_Index.csv": {
        "url": "https://raw.githubusercontent.com/bambooforest/tono_db/main/data/Tonogenesis%20-%20Index.csv",
        "license": "CC BY 4.0",
        "source_name": "tono_db index",
    },
    "tono_db/languoid.csv": {
        "url": "https://raw.githubusercontent.com/bambooforest/tono_db/main/data/languoid.csv",
        "license": "CC BY 4.0",
        "source_name": "tono_db languoids",
    },
    "clts/sounds.tsv": {
        "url": "https://raw.githubusercontent.com/cldf-clts/clts/master/data/sounds.tsv",
        "license": "CC BY 4.0",
        "source_name": "CLTS sounds.tsv",
    },
    "clts/features.tsv": {
        "url": "https://raw.githubusercontent.com/cldf-clts/clts/master/data/features.tsv",
        "license": "CC BY 4.0",
        "source_name": "CLTS features.tsv",
    },
    "clts/diachronica.tsv": {
        "url": "https://raw.githubusercontent.com/cldf-clts/clts/master/pkg/transcriptiondata/diachronica.tsv",
        "license": "CC BY 4.0",
        "source_name": "CLTS diachronica transcription mappings",
    },
    "clics3/clics3-network.gml.zip": {
        "url": "https://raw.githubusercontent.com/clics/clics3/master/clics3-network.gml.zip",
        "license": "CC BY 4.0",
        "source_name": "CLICS3 colexification network",
    },
    "concepticon/Pagel-2007-200.tsv": {
        "url": "https://raw.githubusercontent.com/concepticon/concepticon-data/master/concepticondata/conceptlists/Pagel-2007-200.tsv",
        "license": "CC BY 4.0",
        "source_name": "Concepticon Pagel-2007-200 stability",
    },
    "concepticon/Holman-2008-100.tsv": {
        "url": "https://raw.githubusercontent.com/concepticon/concepticon-data/master/concepticondata/conceptlists/Holman-2008-100.tsv",
        "license": "CC BY 4.0",
        "source_name": "Concepticon Holman-2008-100 stability",
    },
    "concepticon/Tadmor-2009-100.tsv": {
        "url": "https://raw.githubusercontent.com/concepticon/concepticon-data/master/concepticondata/conceptlists/Tadmor-2009-100.tsv",
        "license": "CC BY 4.0",
        "source_name": "Concepticon Tadmor-2009-100 Leipzig-Jakarta",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all(force: bool = False) -> dict[str, object]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict[str, object]] = {}
    for rel_path, meta in SOURCES.items():
        dst = RAW_DIR / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        if force or not dst.exists() or dst.stat().st_size == 0:
            req = urllib.request.Request(
                meta["url"],
                headers={"User-Agent": "SynthPhylo-Priors-Fetcher/0.1"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            dst.write_bytes(data)
            status = "downloaded"
        else:
            status = "cached"
        entries[rel_path] = {
            "url": meta["url"],
            "source_name": meta["source_name"],
            "license": meta["license"],
            "size_bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "status": status,
        }
        print(f"[{status}] {rel_path} ({entries[rel_path]['size_bytes']} bytes)")

    manifest = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(RAW_DIR),
        "file_count": len(entries),
        "files": entries,
    }
    manifest_path = RAW_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    return manifest


if __name__ == "__main__":
    force = "--force" in sys.argv
    download_all(force=force)
