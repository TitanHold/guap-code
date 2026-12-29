"""Validate guap-code's tos-policy.json invariants and optional upstream baseline parity.

Rules (when --upstream is supplied):
  * every upstream forbidden path substring must be present in guap-code
  * forbidden_provenance_regex and guap_synthetic_source_id must be identical
  * every upstream allowed license must be allowed in guap-code
  * every upstream repo_banned_patterns regex must be present in guap-code

Exit 0 when compliant, 1 on drift or invalid local policy, 2 when an explicit --upstream path is missing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL = REPO_ROOT / "config" / "tos-policy.json"


def validate_self(local: dict) -> list[str]:
    issues: list[str] = []
    required = (
        "forbidden_train_path_substrs",
        "forbidden_provenance_regex",
        "allowed_record_licenses",
        "guap_synthetic_source_id",
        "streams",
    )
    for key in required:
        if key not in local:
            issues.append(f"local policy missing required key {key!r}")
    if "forbidden_provenance_regex" in local:
        try:
            re.compile(local["forbidden_provenance_regex"], re.IGNORECASE)
        except re.error as exc:
            issues.append(f"invalid forbidden_provenance_regex: {exc}")
    streams = local.get("streams") or {}
    if "A" not in streams or "B" not in streams:
        issues.append("local policy must define both streams 'A' and 'B'")
    elif "open_weight_distill" in (streams["A"].get("allowed_record_classes") or []):
        issues.append("stream 'A' must not allow 'open_weight_distill'")
    return issues


def check(upstream: dict, local: dict) -> list[str]:
    issues = validate_self(local)
    missing_paths = set(upstream["forbidden_train_path_substrs"]) - set(local["forbidden_train_path_substrs"])
    if missing_paths:
        issues.append(f"forbidden_train_path_substrs missing upstream entries: {sorted(missing_paths)}")
    if upstream["forbidden_provenance_regex"] != local["forbidden_provenance_regex"]:
        issues.append("forbidden_provenance_regex differs from upstream policy")
    if upstream["guap_synthetic_source_id"] != local["guap_synthetic_source_id"]:
        issues.append("guap_synthetic_source_id differs from upstream policy")
    missing_lic = set(upstream["allowed_record_licenses"]) - set(local["allowed_record_licenses"])
    if missing_lic:
        issues.append(f"allowed_record_licenses missing upstream entries: {sorted(missing_lic)}")
    up_banned = {b["regex"] for b in upstream.get("repo_banned_patterns", [])}
    lo_banned = {b["regex"] for b in local.get("repo_banned_patterns", [])}
    if up_banned - lo_banned:
        issues.append(f"repo_banned_patterns missing upstream entries: {sorted(up_banned - lo_banned)}")
    return issues


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--upstream", default="", help="Optional path to an upstream baseline tos-policy.json")
    args = p.parse_args(argv)
    local = json.loads(LOCAL.read_text(encoding="utf-8"))
    if not args.upstream:
        issues = validate_self(local)
        for i in issues:
            print(f"ERROR: {i}")
        print("OK: guap-code tos-policy.json passed self-validation" if not issues else f"FAIL: {len(issues)} issue(s)")
        return 1 if issues else 0

    up_path = Path(args.upstream)
    if not up_path.exists():
        print(f"SKIP: upstream policy not found at {up_path}")
        return 2
    issues = check(json.loads(up_path.read_text(encoding="utf-8")), local)
    for i in issues:
        print(f"DRIFT: {i}")
    print("OK: guap-code policy is a superset of upstream baseline" if not issues else f"FAIL: {len(issues)} drift issue(s)")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
