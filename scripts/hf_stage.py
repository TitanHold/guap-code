"""Validate, secret-scan, and stage guap-code training data to a private Hugging Face dataset repo.

Drive-free transport for Colab: local JSONL -> policy check (per stream) -> built-in secret scanner
-> manifest (LF-normalized SHA-256) -> private HF dataset repo. Also uploads a `tooling/` snapshot
(guap_code package + config + licenses) so the Colab notebook needs neither Google Drive nor a
pushed GitHub repo.

Examples:
  python scripts/hf_stage.py --stream A --inputs data/clippy_ui.jsonl --dry-run
  python scripts/hf_stage.py --stream A --inputs data/clippy_ui.jsonl --repo adpaolucci/guap-code-data
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from guap_code.policy import Policy, iter_jsonl, sha256_lf, validate_jsonl  # noqa: E402

DEFAULT_REPO = "adpaolucci/guap-code-data"
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
TOOLING = ["guap_code", "config", "licenses", "requirements-colab.txt", "LICENSE", "AGENTS.md", "README.md", ".agents"]

# Standalone built-in high-confidence credential / secret families (no external repo required).
BUILTIN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_classic_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9\-_]{20,}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("bearer_jwt", re.compile(r"\bBearer\s+eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
)


def detect_secrets(text: str) -> list[str]:
    """Scan a serialized record for common secret / credential patterns."""
    return [label for label, pattern in BUILTIN_SECRET_PATTERNS if pattern.search(text)]


def _validate_hf_repo(repo: str) -> str:
    if not _HF_REPO_RE.match(repo) or ".." in repo:
        raise SystemExit(f"Invalid --repo {repo!r}: expected 'owner/name' without '..'")
    return repo


def load_secret_detector(scanner_path: Path | None = None) -> Callable[[str], list[str]]:
    """Return the built-in secret detector, or load an explicit external --secret-scanner module."""
    if scanner_path is None:
        return detect_secrets
    if not scanner_path.exists():
        raise SystemExit(f"Secret scanner not found at {scanner_path}")
    spec = importlib.util.spec_from_file_location("_external_secret_scanner", scanner_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.detect_secrets


def scan_file(path: Path, detect: Callable[[str], list[str]]) -> list[str]:
    hits: list[str] = []
    for idx, obj in iter_jsonl(path):
        found = detect(json.dumps(obj, ensure_ascii=False))
        if found:
            hits.append(f"{path.name}:{idx}: secret pattern(s) {found}")
    return hits


def stage(args: argparse.Namespace) -> dict[str, Any]:
    _validate_hf_repo(args.repo)
    policy = Policy.load(args.policy)
    scanner_arg = getattr(args, "secret_scanner", None)
    detect = load_secret_detector(Path(scanner_arg).resolve() if scanner_arg else None)
    inputs = [Path(p) for p in args.inputs]
    vals = [Path(p) for p in (args.val or [])]
    errors: list[str] = []
    reports = []
    # Detect duplicate basenames before copying so no shard is silently overwritten.
    seen_inputs: dict[str, Path] = {}
    for f in inputs:
        if f.name in seen_inputs:
            errors.append(f"duplicate input basename {f.name!r}: {seen_inputs[f.name]} and {f}")
        else:
            seen_inputs[f.name] = f
    seen_vals: dict[str, Path] = {}
    for f in vals:
        if f.name in seen_vals:
            errors.append(f"duplicate val basename {f.name!r}: {seen_vals[f.name]} and {f}")
        else:
            seen_vals[f.name] = f
    for f in inputs + vals:
        if not f.exists():
            errors.append(f"missing input {f}")
            continue
        rep = validate_jsonl(f, policy, args.stream)
        reports.append(rep)
        errors += rep["errors"]
        errors += scan_file(f, detect)
    summary: dict[str, Any] = {"stream": args.stream, "repo": args.repo, "files": reports, "errors": errors[:50]}
    if errors:
        summary["ok"] = False
        return summary

    staging = Path(tempfile.mkdtemp(prefix="guap-code-stage-"))
    try:
        manifest: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "policy_sha256": policy.sha256(),
            "files": {},
        }
        for f in inputs:
            dest = staging / "streams" / args.stream / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
            manifest["files"][f"streams/{args.stream}/{f.name}"] = sha256_lf(f)
        for f in vals:
            dest = staging / "val" / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
            manifest["files"][f"val/{f.name}"] = sha256_lf(f)
        if not args.no_tooling:
            for item in TOOLING:
                src = REPO_ROOT / item
                dst = staging / "tooling" / item
                if src.is_dir():
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                elif src.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
            tooling_root = staging / "tooling"
            if tooling_root.exists():
                for tf in sorted(p for p in tooling_root.rglob("*") if p.is_file()):
                    rel = tf.relative_to(staging).as_posix()
                    manifest["files"][rel] = sha256_lf(tf)
        manifest_name = f"manifest-{args.stream}.json"
        (staging / manifest_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
        summary["manifest"] = manifest
        summary["ok"] = True
        if args.dry_run:
            summary["dry_run"] = True
            return summary

        from huggingface_hub import HfApi  # type: ignore

        api = HfApi()
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        info = api.repo_info(args.repo, repo_type="dataset")
        if not getattr(info, "private", False):
            raise SystemExit(f"Refusing to upload: dataset repo {args.repo} is not private")
        api.upload_folder(
            repo_id=args.repo,
            repo_type="dataset",
            folder_path=str(staging),
            commit_message=f"stage stream {args.stream}: {', '.join(f.name for f in inputs)}",
        )
        summary["url"] = f"https://huggingface.co/datasets/{args.repo}"
        return summary
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stream", choices=["A", "B"], required=True)
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--val", nargs="*")
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--policy", default=None)
    p.add_argument("--secret-scanner", default=None, help="Optional path to external Python module defining detect_secrets()")
    p.add_argument("--no-tooling", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    summary = stage(args)
    print(json.dumps({k: v for k, v in summary.items() if k != "manifest"}, indent=2))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
