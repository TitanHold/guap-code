"""Verify guap-code's policy is a strict superset of guap-ai's tos-policy.json.

Rules:
  * every guap-ai forbidden path substring must be present in guap-code
  * forbidden_provenance_regex and guap_synthetic_source_id must be identical
  * every guap-ai allowed license must be allowed in guap-code
  * every guap-ai repo_banned_patterns regex must be present in guap-code

Exit 0 when compliant, 1 on drift, 2 when the guap-ai policy is not found (CI without sibling repo).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM = REPO_ROOT.parent / "guap-ai" / "antigravity" / "config" / "tos-policy.json"
LOCAL = REPO_ROOT / "config" / "tos-policy.json"


def check(upstream: dict, local: dict) -> list[str]:
    issues: list[str] = []
    missing_paths = set(upstream["forbidden_train_path_substrs"]) - set(local["forbidden_train_path_substrs"])
    if missing_paths:
        issues.append(f"forbidden_train_path_substrs missing upstream entries: {sorted(missing_paths)}")
    if upstream["forbidden_provenance_regex"] != local["forbidden_provenance_regex"]:
        issues.append("forbidden_provenance_regex differs from guap-ai")
    if upstream["guap_synthetic_source_id"] != local["guap_synthetic_source_id"]:
        issues.append("guap_synthetic_source_id differs from guap-ai")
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
    p.add_argument("--upstream", default=str(DEFAULT_UPSTREAM))
    args = p.parse_args(argv)
    up_path = Path(args.upstream)
    if not up_path.exists():
        print(f"SKIP: guap-ai policy not found at {up_path}")
        return 2
    issues = check(json.loads(up_path.read_text(encoding="utf-8")), json.loads(LOCAL.read_text(encoding="utf-8")))
    for i in issues:
        print(f"DRIFT: {i}")
    print("OK: guap-code policy is a superset of guap-ai" if not issues else f"FAIL: {len(issues)} drift issue(s)")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
