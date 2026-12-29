"""Headless Colab launcher for guap-code training runs (Colab CLI, no browser, no Google Drive).

Flow: record compute-unit (CU) usage -> `colab new --gpu <G>` -> stage HF token atomically (mode 0600)
via stdin -> fetch tooling + data from the private HF dataset -> pip install -> policy validation ->
start the trainer in the background on the VM (wrapped in `timeout` as a VM-side hard cap) -> poll
every N minutes (log tail, CU usage, budget caps) -> download metrics/logs -> write calibration.json
-> `colab stop` (always, unless --keep).

Never calls `colab drivemount`; the VM setup asserts Drive is not mounted.

Example:
  python scripts/colab_launch.py --stream A --gpu A100 --run-name pilot-e4b --max-steps 200 --max-hours 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PIN = "google-colab-cli==0.8.1"
DEFAULT_DATA_REPO = "adpaolucci/guap-code-data"
VM_DATA = "/content/data"
VM_TOOLING = f"{VM_DATA}/tooling"
VM_TOKEN = "/content/.hf_token"
VM_LOG = "/content/train.log"
VM_PID = "/content/train.pid"
VM_RC = "/content/train.rc"
GPUS = ("T4", "L4", "G4", "A100", "H100")
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")


def validate_run_name(name: str) -> str:
    if not _RUN_NAME_RE.match(name) or ".." in name:
        raise ValueError(f"Invalid run_name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$ without '..'")
    return name


def validate_hf_repo(repo: str, label: str = "repo") -> str:
    if not _HF_REPO_RE.match(repo) or ".." in repo:
        raise ValueError(f"Invalid {label} {repo!r}: expected 'owner/name' without '..'")
    return repo


def colab_cmd(colab_bin: str | None) -> list[str]:
    if colab_bin:
        return [colab_bin]
    found = shutil.which("colab")
    if not found:  # `uv tool install` default location when ~/.local/bin is not on PATH
        for name in ("colab.exe", "colab"):
            cand = Path.home() / ".local" / "bin" / name
            if cand.exists():
                found = str(cand)
                break
    return [found] if found else ["uvx", "--from", CLI_PIN, "colab"]


class Colab:
    def __init__(self, base: list[str], session: str, dry_run: bool = False):
        self.base, self.session, self.dry_run = base, session, dry_run

    def run(self, *args: str, stdin: str | None = None, check: bool = True, timeout: int = 1800) -> str:
        cmd = [*self.base, *args]
        if "drivemount" in args:
            raise RuntimeError("colab drivemount is forbidden by guap-code policy (no Google Drive data paths)")
        printable = " ".join(cmd)
        if self.dry_run:
            print(f"[dry-run] {printable}" + (f"  <<< {len(stdin)} chars stdin" if stdin else ""), flush=True)
            return ""
        proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
        out = (proc.stdout or "") + (proc.stderr or "")
        if check and proc.returncode != 0:
            raise RuntimeError(f"`{printable}` failed ({proc.returncode}):\n{out[-4000:]}")
        return out

    def exec_py(self, code: str, **kw: Any) -> str:
        return self.run("exec", "-s", self.session, stdin=code, **kw)


_NUM = r"([0-9][0-9,]*(?:\.[0-9]+)?)"


def parse_usage(text: str) -> dict[str, Any]:
    """Best-effort parse of `colab usage` output (format not contractually stable; raw text is kept)."""
    out: dict[str, Any] = {"raw": text.strip()[-2000:]}
    low = text.lower()
    for key, pats in {
        "balance": [rf"balance[^0-9\n]*{_NUM}", rf"{_NUM}\s*(?:compute units|cus?)\b[^\n]*(?:remaining|available|left)"],
        "rate_per_hour": [rf"rate[^0-9\n]*{_NUM}", rf"{_NUM}\s*(?:compute units|cus?)\s*(?:/|per)\s*h"],
    }.items():
        for pat in pats:
            m = re.search(pat, low)
            if m:
                out[key] = float(m.group(1).replace(",", ""))
                break
    return out


def setup_code(stream: str, data_repo: str, expected_policy_sha256: str | None = None) -> str:
    if stream not in ("A", "B"):
        raise ValueError(f"Invalid stream {stream!r}; expected 'A' or 'B'")
    validate_hf_repo(data_repo, "data_repo")
    data_repo_lit = json.dumps(data_repo)
    stream_lit = json.dumps(stream)
    vm_data_lit = json.dumps(VM_DATA)
    vm_tooling_lit = json.dumps(VM_TOOLING)
    vm_token_lit = json.dumps(VM_TOKEN)
    pol_sha_lit = json.dumps(expected_policy_sha256)
    return f'''
import os, json, subprocess, pathlib, hashlib
assert not os.path.ismount("/content/drive"), "Google Drive is mounted; guap-code forbids Drive data paths."
vm_token = {vm_token_lit}
vm_data = pathlib.Path({vm_data_lit})
vm_tooling = {vm_tooling_lit}
stream = {stream_lit}
expected_policy_sha = {pol_sha_lit}
os.chmod(vm_token, 0o600)
os.environ["HF_TOKEN"] = pathlib.Path(vm_token).read_text(encoding="utf-8").strip()
from huggingface_hub import snapshot_download
snapshot_download({data_repo_lit}, repo_type="dataset", local_dir=str(vm_data),
                  allow_patterns=[f"streams/{{stream}}/*", "val/*", "tooling/**", f"manifest-{{stream}}.json"])
m = json.loads((vm_data / f"manifest-{{stream}}.json").read_text(encoding="utf-8"))
if expected_policy_sha is not None:
    assert m.get("policy_sha256") == expected_policy_sha, f"policy_sha256 mismatch: {{m.get('policy_sha256')}} != {{expected_policy_sha}}"
root = vm_data.resolve()
bad = []
for r, d in m["files"].items():
    if not isinstance(r, str) or "\\\\" in r or pathlib.PurePosixPath(r).is_absolute() or ".." in pathlib.PurePosixPath(r).parts:
        bad.append((r, "unsafe-path"))
        continue
    fp = (vm_data / r).resolve()
    if not fp.is_relative_to(root):
        bad.append((r, "escapes-root"))
        continue
    if not fp.is_file():
        bad.append((r, "missing"))
        continue
    if hashlib.sha256(fp.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest() != d:
        bad.append((r, "sha-mismatch"))
# Two-way check: reject unlisted JSONL files under streams/<stream>/ and val/ and unlisted tooling files.
extra = []
for sub, pat in ((vm_data / "streams" / stream, "*.jsonl"), (vm_data / "val", "*.jsonl")):
    if sub.is_dir():
        for fp in sub.rglob(pat):
            rel = fp.relative_to(vm_data).as_posix()
            if rel not in m["files"]:
                extra.append(rel)
tooling_dir = vm_data / "tooling"
if tooling_dir.is_dir() and any(k.startswith("tooling/") for k in m["files"]):
    for fp in tooling_dir.rglob("*"):
        if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
            rel = fp.relative_to(vm_data).as_posix()
            if rel not in m["files"]:
                extra.append(rel)
assert not bad, f"manifest mismatch: {{bad}}"
assert not extra, f"unlisted files in dataset snapshot: {{extra}}"
r = subprocess.run(["pip", "install", "-q", "-r", f"{{vm_tooling}}/requirements-colab.txt"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert r.returncode == 0, "pip install failed"
r = subprocess.run(["python", "-m", "guap_code.train_sft", "--stream", stream, "--data-dir", str(vm_data), "--validate-only"],
                   cwd=vm_tooling, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-1500:])
assert r.returncode == 0, "policy validation failed"
print("GUAP_SETUP_OK", subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
'''


def train_args(a: argparse.Namespace) -> list[str]:
    args = ["--stream", a.stream, "--data-dir", VM_DATA, "--model", a.model, "--max-seq-length", str(a.max_seq_length),
            "--max-steps", str(a.max_steps), "--run-name", a.run_name, "--hub-model-repo", a.model_repo,
            "--output-dir", "/content/outputs", "--save-steps", str(a.save_steps)]
    if a.epochs is not None:
        args += ["--epochs", str(a.epochs)]
    if a.load_in_4bit:
        args.append("--load-in-4bit")
    if a.resume:
        args.append("--resume")
    if a.export_gguf:
        args.append("--export-gguf")
    return args


def start_code(a: argparse.Namespace) -> str:
    import shlex

    inner = "python -m guap_code.train_sft " + " ".join(shlex.quote(x) for x in train_args(a))
    if not math.isfinite(a.max_hours) or a.max_hours <= 0:
        raise ValueError(f"Invalid max_hours {a.max_hours!r}: must be finite and > 0")
    secs = max(1, int(a.max_hours * 3600))
    shell = (f'set -euo pipefail; cd {VM_TOOLING} && export HF_TOKEN="$(cat {VM_TOKEN})" && rm -f {VM_TOKEN}; '
             f'set +e; timeout --signal=INT --kill-after=300 {secs} {inner} > {VM_LOG} 2>&1; rc=$?; set -e; echo "$rc" > {VM_RC}')
    return f'''
import subprocess
p = subprocess.Popen(["nohup", "bash", "-c", {shell!r}], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
with open("{VM_PID}", "w", encoding="utf-8") as _pid_fh:
    _pid_fh.write(str(p.pid))
print("GUAP_STARTED", p.pid)
'''


POLL_CODE = f'''
import os, json, pathlib
pid = int(pathlib.Path("{VM_PID}").read_text(encoding="utf-8"))
alive = os.path.exists(f"/proc/{{pid}}")
rc = pathlib.Path("{VM_RC}").read_text(encoding="utf-8").strip() if pathlib.Path("{VM_RC}").exists() else None
tail = pathlib.Path("{VM_LOG}").read_text(encoding="utf-8", errors="replace")[-1500:] if pathlib.Path("{VM_LOG}").exists() else ""
print("GUAP_POLL " + json.dumps({{"alive": alive, "rc": rc, "tail": tail}}))
'''


def parse_poll(text: str) -> dict[str, Any]:
    for line in text.splitlines():
        if line.startswith("GUAP_POLL "):
            return json.loads(line[len("GUAP_POLL "):])
    return {"alive": None, "rc": None, "tail": text[-500:]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stream", choices=["A", "B"], required=True)
    p.add_argument("--gpu", default="A100,H100,G4,L4",
                   help="GPU or comma-separated fallback order, tried in turn on capacity errors (T4, L4, G4, A100, H100)")
    p.add_argument("--high-mem", action="store_true")
    p.add_argument("--run-name", required=True)
    p.add_argument("--session", default="")
    p.add_argument("--model", default="unsloth/gemma-4-E4B-it")
    p.add_argument("--size-tag", default="e4b")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--export-gguf", action="store_true")
    p.add_argument("--data-repo", default=DEFAULT_DATA_REPO)
    p.add_argument("--model-repo", default="")
    p.add_argument("--max-hours", type=float, default=3.0, help="Hard wall-clock cap (VM-side timeout + local stop)")
    p.add_argument("--max-cu", type=float, default=0.0, help="Stop when CU spent this run exceeds this (0 = off)")
    p.add_argument("--poll-minutes", type=float, default=10.0)
    p.add_argument("--keep", action="store_true", help="Do not `colab stop` at the end")
    p.add_argument("--colab-bin", default="")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "colab"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    try:
        validate_run_name(a.run_name)
        validate_hf_repo(a.data_repo, "--data-repo")
        a.model_repo = a.model_repo or f"adpaolucci/guap-code-{a.stream}-{a.size_tag}"
        validate_hf_repo(a.model_repo, "--model-repo")
        if not math.isfinite(a.max_hours) or a.max_hours <= 0:
            raise ValueError(f"Invalid --max-hours {a.max_hours!r}: must be finite and > 0")
        if not math.isfinite(a.max_cu) or a.max_cu < 0:
            raise ValueError(f"Invalid --max-cu {a.max_cu!r}: must be finite and >= 0")
        if not math.isfinite(a.poll_minutes) or a.poll_minutes <= 0:
            raise ValueError(f"Invalid --poll-minutes {a.poll_minutes!r}: must be finite and > 0")
        if a.max_seq_length <= 0 or a.save_steps <= 0 or a.max_steps == 0:
            raise ValueError("--max-seq-length and --save-steps must be > 0, and --max-steps must be non-zero")
    except ValueError as exc:
        raise SystemExit(str(exc))
    session = a.session or f"gc-{a.stream}-{a.run_name}"[:40]
    colab = Colab(colab_cmd(a.colab_bin or None), session, a.dry_run)
    out_dir = Path(a.out_dir) / a.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_path = REPO_ROOT / "config" / "tos-policy.json"
    expected_policy_sha: str | None = None
    if policy_path.exists():
        import hashlib
        expected_policy_sha = hashlib.sha256(policy_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    calib: dict[str, Any] = {"run": a.run_name, "stream": a.stream, "gpu": a.gpu, "session": session,
                             "model": a.model, "model_repo": a.model_repo,
                             "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "usage_samples": []}

    def sample(tag: str) -> dict[str, Any]:
        u = parse_usage(colab.run("usage", check=False, timeout=120))
        u.update({"tag": tag, "t": round(time.time() - t0, 1)})
        calib["usage_samples"].append(u)
        return u

    t0 = time.time()
    created = False
    try:
        before = sample("before")
        gpus = [g.strip().upper() for g in a.gpu.split(",") if g.strip()]
        bad = [g for g in gpus if g not in GPUS]
        if bad or not gpus:
            raise SystemExit(f"Unsupported GPU(s) {bad}; choose from {GPUS}")
        last_err: Exception | None = None
        for gpu in gpus:
            new_args = ["new", "-s", session, "--gpu", gpu] + (["--high-mem"] if a.high_mem else [])
            try:
                print(colab.run(*new_args, timeout=1800), flush=True)
            except RuntimeError as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("503", "capacity", "unavailable", "failed_precondition")):
                    print(f"[gpu] {gpu} unavailable; trying next option", flush=True)
                    calib.setdefault("gpu_unavailable", []).append(gpu)
                    continue
                raise
            created = True
            calib["gpu"] = gpu
            if gpu in ("T4", "L4") and not a.load_in_4bit:
                a.load_in_4bit = True
                a.max_seq_length = min(a.max_seq_length, 4096)
                print(f"[gpu] {gpu}: switching to QLoRA 4-bit, context {a.max_seq_length}", flush=True)
            break
        if not created:
            raise RuntimeError(f"No GPU available from {gpus}: {last_err}")

        if not a.dry_run:
            from huggingface_hub import get_token  # type: ignore

            token = get_token()
            if not token:
                raise SystemExit("No local Hugging Face token (run `hf auth login`).")
            # Write the token atomically with mode 0600 on the VM without pre-chmod upload exposure.
            write_tok_py = (
                f"import os; fd = os.open({VM_TOKEN!r}, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
                f"with os.fdopen(fd, 'w', encoding='utf-8') as fh: fh.write({token!r})\n"
                "print('GUAP_TOKEN_OK')\n"
            )
            tok_out = colab.exec_py(write_tok_py, timeout=120)
            if "GUAP_TOKEN_OK" not in tok_out:
                raise RuntimeError("Failed to stage HF token securely on VM")

        out = colab.exec_py(setup_code(a.stream, a.data_repo, expected_policy_sha), timeout=3600)
        print(out[-2500:], flush=True)
        if not a.dry_run and "GUAP_SETUP_OK" not in out:
            raise RuntimeError("VM setup did not report GUAP_SETUP_OK")
        print(colab.exec_py(start_code(a)), flush=True)

        deadline = t0 + a.max_hours * 3600 + 900
        status: dict[str, Any] = {}
        while not a.dry_run:
            time.sleep(max(60.0, a.poll_minutes * 60))
            status = parse_poll(colab.exec_py(POLL_CODE, check=False, timeout=300))
            u = sample("poll")
            spent = (before["balance"] - u["balance"]) if (before.get("balance") is not None and u.get("balance") is not None) else None
            print(f"[poll {round((time.time()-t0)/60)}m] alive={status.get('alive')} rc={status.get('rc')} "
                  f"cu_spent={spent}\n{status.get('tail', '')[-600:]}", flush=True)
            if status.get("alive") is False or status.get("rc") is not None:
                break
            if a.max_cu and spent is not None and spent > a.max_cu:
                print(f"[budget] CU spent {spent} > --max-cu {a.max_cu}; stopping.", flush=True)
                calib["stopped_reason"] = "max_cu"
                break
            if time.time() > deadline:
                calib["stopped_reason"] = "max_hours"
                break
        calib["final_status"] = status

        for remote, local in ((f"/content/outputs/{a.run_name}/final/run_metrics.json", "run_metrics.json"),
                              (f"/content/outputs/{a.run_name}/provenance.json", "provenance.json"),
                              (VM_LOG, "train.log")):
            colab.run("download", "-s", session, remote, str(out_dir / local), check=False, timeout=600)
        after = sample("after")
        hours = (time.time() - t0) / 3600
        calib["hours"] = round(hours, 3)
        if before.get("balance") is not None and after.get("balance") is not None:
            used = round(before["balance"] - after["balance"], 2)
            calib.update({"cu_used": used, "cu_per_hour": round(used / max(hours, 1e-6), 2)})
        metrics_path = out_dir / "run_metrics.json"
        if metrics_path.exists():
            try:
                calib["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                calib["metrics_error"] = str(exc)
        if a.dry_run:
            return 0
        return 0 if (status.get("rc") == "0" and not calib.get("stopped_reason")) else 1
    finally:
        if created and not a.dry_run:
            try:
                colab.exec_py(f"import os; os.path.exists({VM_TOKEN!r}) and os.remove({VM_TOKEN!r})", check=False, timeout=60)
            except Exception:
                pass
        if created and not a.keep:
            try:
                colab.run("stop", "-s", session, check=False, timeout=600)
                calib["stopped"] = True
            except Exception as exc:  # never leave the launcher without reporting
                calib["stop_error"] = str(exc)
                print(f"!! colab stop failed; stop session {session} manually: {exc}", flush=True)
        calib["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (out_dir / "calibration.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
        print(f"calibration -> {out_dir / 'calibration.json'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
