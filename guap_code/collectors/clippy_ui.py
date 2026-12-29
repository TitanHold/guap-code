"""Collector: rust-lang/rust-clippy `tests/ui` -> diagnostic (+ gold fix) SFT records.

Each UI test is a `.rs` file with the expected clippy output in `.stderr` and, for machine-applicable
lints, the auto-fixed source in `.fixed`. compiletest directives (`//@ ...`) and inline error
annotations (`//~ ...`) are stripped from the prompt so the answer does not leak.

Usage:
  git -c core.protectNTFS=false clone --filter=blob:none --sparse https://github.com/rust-lang/rust-clippy data/raw/rust-clippy
  git -C data/raw/rust-clippy sparse-checkout set tests/ui
  python -m guap_code.collectors.clippy_ui --repo data/raw/rust-clippy --out data/clippy_ui.jsonl --val-out data/val_clippy_ui.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterator

from . import require_verified

SOURCE_ID = "rust-lang/rust-clippy:tests/ui"
LICENSE = "MIT-OR-Apache-2.0"
MAX_CHARS = 12000
_ANNOT = re.compile(r"\s*//~.*$")
_LINT = re.compile(r"^(?:warning|error)(?:\[\w+\])?: .*$", re.MULTILINE)
_LINT_NAME = re.compile(r"`-[DW] clippy::([a-z0-9_-]+)`|#!?\[(?:deny|warn)\(clippy::([a-z0-9_]+)\)\]")

PROMPT_FIX = (
    "Review this Rust code (`src/main.rs`) as `cargo clippy` would. For each warning, give the lint, the location and "
    "why it matters, then provide the corrected code.\n\n```rust\n{code}\n```"
)
PROMPT_DIAG = (
    "Review this Rust code (`src/main.rs`) as `cargo clippy` would. For each warning or error, give the lint, the "
    "location and why it matters.\n\n```rust\n{code}\n```"
)


def clean_source(text: str) -> str:
    """Strip compiletest directives/annotations while preserving line numbers (stderr cites them)."""
    out: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith("//@"):
            out.append("")
            continue
        out.append(_ANNOT.sub("", line).rstrip())
    return "\n".join(out).rstrip("\n") + "\n"


def lint_names(stderr: str) -> list[str]:
    names: list[str] = []
    for m in _LINT_NAME.finditer(stderr):
        n = (m.group(1) or m.group(2) or "").replace("-", "_")
        if n and n not in names:
            names.append(n)
    return names


def build_record(rs: Path, root: Path, commit: str) -> dict[str, Any] | None:
    stderr_p, fixed_p = rs.with_suffix(".stderr"), rs.with_suffix(".fixed")
    if not stderr_p.exists():
        return None
    code = clean_source(rs.read_text(encoding="utf-8", errors="replace"))
    stderr = stderr_p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
    # The UI-test filename usually *is* the lint name; present it as an ordinary crate file instead.
    stderr = stderr.replace(rs.relative_to(root).as_posix(), "src/main.rs").replace("$DIR/" + rs.name, "src/main.rs")
    if not stderr or not _LINT.search(stderr) or len(code) > MAX_CHARS or len(stderr) > MAX_CHARS:
        return None
    fixed = clean_source(fixed_p.read_text(encoding="utf-8", errors="replace")) if fixed_p.exists() else None
    if fixed is not None and (len(fixed) > MAX_CHARS or fixed == code):
        fixed = None
    rel = rs.relative_to(root).as_posix()
    if fixed:
        user = PROMPT_FIX.format(code=code.rstrip())
        answer = f"Clippy reports:\n\n```text\n{stderr}\n```\n\nCorrected code:\n\n```rust\n{fixed.rstrip()}\n```"
        task = "diagnostics+fix"
    else:
        user = PROMPT_DIAG.format(code=code.rstrip())
        answer = f"Clippy reports:\n\n```text\n{stderr}\n```"
        task = "diagnostics"
    return {
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
        "metadata": {
            "source_id": SOURCE_ID,
            "license": LICENSE,
            "record_class": "human_open_source",
            "upstream_path": rel,
            "upstream_commit": commit,
            "language": "rust",
            "task": task,
            "lints": lint_names(code + "\n" + stderr),
        },
    }


def iter_records(repo: Path, commit: str) -> Iterator[dict[str, Any]]:
    root = repo
    for rs in sorted((repo / "tests" / "ui").rglob("*.rs")):
        if rs.name.endswith(".fixed.rs"):
            continue
        rec = build_record(rs, root, commit)
        if rec:
            yield rec


def is_val(rel: str, pct: float) -> bool:
    h = int(hashlib.sha256(rel.encode()).hexdigest()[:8], 16)
    return (h % 10000) < pct * 100


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val-out", default="")
    p.add_argument("--val-pct", type=float, default=3.0)
    args = p.parse_args(argv)
    if not (0.0 <= args.val_pct <= 100.0):
        raise SystemExit(f"Invalid --val-pct {args.val_pct!r}: expected value between 0 and 100")
    src = require_verified(SOURCE_ID)
    if src["license"] != LICENSE:
        raise SystemExit(f"License mismatch for {SOURCE_ID}: registry {src['license']!r} vs collector {LICENSE!r}")
    repo = Path(args.repo)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    out, val_out = Path(args.out), Path(args.val_out) if args.val_out else None
    out.parent.mkdir(parents=True, exist_ok=True)
    if val_out:
        val_out.parent.mkdir(parents=True, exist_ok=True)
    n_train = n_val = n_fix = 0
    with out.open("w", encoding="utf-8", newline="\n") as ft:
        fv = val_out.open("w", encoding="utf-8", newline="\n") if val_out else None
        try:
            for rec in iter_records(repo, commit):
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                n_fix += rec["metadata"]["task"] == "diagnostics+fix"
                if fv and is_val(rec["metadata"]["upstream_path"], args.val_pct):
                    fv.write(line)
                    n_val += 1
                else:
                    ft.write(line)
                    n_train += 1
        finally:
            if fv:
                fv.close()
    print(json.dumps({"commit": commit, "train": n_train, "val": n_val, "with_fix": n_fix}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
