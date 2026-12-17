"""Data collectors. Each collector only ingests sources with license_verified=true in config/sources.json."""

from __future__ import annotations

import json
from pathlib import Path

SOURCES_PATH = Path(__file__).resolve().parents[2] / "config" / "sources.json"


def require_verified(source_id: str, path: Path = SOURCES_PATH) -> dict:
    """Fail closed unless the source is registered, license-verified, and has recorded evidence."""
    reg = json.loads(path.read_text(encoding="utf-8"))
    for src in reg["sources"]:
        if src["id"] == source_id:
            if not src.get("license_verified") or not str(src.get("license_evidence", "")).strip():
                raise SystemExit(f"Source {source_id} is not license-verified in {path.name}; refusing to collect.")
            return src
    raise SystemExit(f"Source {source_id} is not registered in {path.name}; refusing to collect.")
