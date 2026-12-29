"""Generate the Colab notebooks under notebooks/ from source (keeps .ipynb diffs reviewable).

Run: python scripts/build_notebooks.py   (CI checks the committed notebooks are up to date with --check)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = REPO_ROOT / "notebooks"
REPO_SLUG = "TitanHold/guap-code"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str, title: str | None = None) -> dict:
    meta: dict = {"cellView": "form"} if title else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "machine_shape": "hm", "gpuType": "A100", "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


SFT_CELLS = [
    md(
        f"""
# guap-code: Colab training notebook (Stream A / B)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO_SLUG}/blob/main/notebooks/colab_sft.ipynb)

Fine-tunes a **Gemma 4** LoRA for code analysis (Rust first, plus C/C++, Python, TS/JS, Java/Go) on a Colab GPU
and publishes adapters (and optionally GGUF) to a **private** Hugging Face model repo.

| Mode | What it does |
|---|---|
| `pilot` | 200 steps at 8K context. Measures seconds/step, tokens/s and compute units (CU) per hour for this GPU |
| `full` | 2 epochs at the GPU's preset context; checkpoints every 50 steps, resumable after disconnects |

### Quick start
1. **Runtime > Change runtime type**: pick **H100**, **A100** or **G4** (L4/T4 work, using 4-bit at 4K context).
2. Add a **Colab Secret** named `HF_TOKEN` (key icon, left sidebar): a fine-grained HF token with read on
   `adpaolucci/guap-code-data` and write on `adpaolucci/guap-code-*`. Toggle **Notebook access** on.
3. Note your CU balance under **Runtime > View resources**, fill in the form below, then **Runtime > Run all**.

### Rules (enforced in code)
- **No Google Drive.** Data and tooling come from the private HF dataset; checkpoints go to private HF model repos.
- **No proprietary-model data.** Don't use Colab's Gemini features or the Antigravity CLI to generate or label training data.
- **Streams stay separate.** Stream A (verified, no teacher model) and Stream B (A plus open-weight distillation) publish to separate repos for cross-verification.
"""
    ),
    md("## 1. Configure"),
    code(
        """
#@title Run configuration { display-mode: "form" }
STREAM = "A"  #@param ["A", "B"]
RUN_MODE = "pilot"  #@param ["pilot", "full"]
SIZE_TAG = "e4b"  #@param ["e4b", "12b"]
RUN_NAME = ""  #@param {type:"string"}
DATA_REPO = "adpaolucci/guap-code-data"  #@param {type:"string"}
HF_OWNER = "adpaolucci"  #@param {type:"string"}
RESUME = True  #@param {type:"boolean"}
EXPORT_GGUF = False  #@param {type:"boolean"}
CU_BALANCE_BEFORE = 0.0  #@param {type:"number"}
AUTO_DISCONNECT = False  #@param {type:"boolean"}

import datetime, re
MODEL = {"e4b": "unsloth/gemma-4-E4B-it", "12b": "unsloth/gemma-4-12b-it"}[SIZE_TAG]
RUN_NAME = RUN_NAME.strip() or f"{RUN_MODE}-{SIZE_TAG}-{datetime.datetime.now(datetime.timezone.utc):%Y%m%d-%H%M}"
DATA_REPO = DATA_REPO.strip()
HF_OWNER = HF_OWNER.strip()
assert re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\\Z", RUN_NAME) and ".." not in RUN_NAME, f"Invalid RUN_NAME: {RUN_NAME!r}"
assert re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\\Z", DATA_REPO) and ".." not in DATA_REPO, f"Invalid DATA_REPO: {DATA_REPO!r}"
assert re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\\Z", HF_OWNER) and ".." not in HF_OWNER, f"Invalid HF_OWNER: {HF_OWNER!r}"
MODEL_REPO = f"{HF_OWNER}/guap-code-{STREAM}-{SIZE_TAG}"
print(f"stream={STREAM} mode={RUN_MODE} model={MODEL}\\nrun={RUN_NAME} -> {MODEL_REPO}")
""",
        title="Run configuration",
    ),
    code(
        """
#@title Guards and GPU preset { display-mode: "form" }
import json, os, subprocess, sys, time
assert not os.path.ismount("/content/drive"), (
    "Google Drive is mounted. guap-code forbids Drive as a training-data path: "
    "Runtime > Disconnect and delete runtime, then re-run without mounting Drive.")
proc = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                      capture_output=True, text=True)
assert proc.returncode == 0, f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}"
lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
assert lines, "No GPU attached: Runtime > Change runtime type."
parts = [p.strip() for p in lines[0].split(",")]
assert len(parts) >= 2, f"Unexpected nvidia-smi output: {lines[0]!r}"
GPU_NAME, GPU_MEM_MB = parts[0], int(parts[1])
LOAD_IN_4BIT, BATCH, GRAD_ACCUM = False, 2, 8
if GPU_MEM_MB >= 70000:          # H100 80 GB, A100 80 GB, G4 96 GB
    MAX_SEQ_LENGTH = 16384
elif GPU_MEM_MB >= 38000:        # A100 40 GB
    MAX_SEQ_LENGTH = 8192
else:                            # L4 24 GB, T4 16 GB
    LOAD_IN_4BIT, MAX_SEQ_LENGTH, BATCH, GRAD_ACCUM = True, 4096, 1, 16
if SIZE_TAG == "12b" and GPU_MEM_MB < 70000:
    LOAD_IN_4BIT = True
if RUN_MODE == "pilot":
    MAX_STEPS, MAX_SEQ_LENGTH = 200, min(MAX_SEQ_LENGTH, 8192)
else:
    MAX_STEPS = -1
print(f"GPU={GPU_NAME} ({GPU_MEM_MB} MB) 4bit={LOAD_IN_4BIT} ctx={MAX_SEQ_LENGTH} "
      f"batch={BATCH}x{GRAD_ACCUM} steps={'2 epochs' if MAX_STEPS < 0 else MAX_STEPS}")
NOTEBOOK_T0 = time.time()
""",
        title="Guards and GPU preset",
    ),
    md("## 2. Fetch tooling and data (private Hugging Face, no Drive)"),
    code(
        """
#@title Authenticate and download { display-mode: "form" }
from google.colab import userdata
try:
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as exc:
    raise SystemExit("Add a Colab Secret named HF_TOKEN and enable Notebook access (key icon, left sidebar).") from exc
# Keep HF_TOKEN in process environment only (inherited by subprocesses); do not write plaintext to /content/.hf_token.
from huggingface_hub import snapshot_download
DATA_DIR = snapshot_download(
    DATA_REPO, repo_type="dataset", local_dir="/content/data",
    allow_patterns=[f"streams/{STREAM}/*", "val/*", "tooling/**", f"manifest-{STREAM}.json"])
TOOLING = f"{DATA_DIR}/tooling"
streams = sorted(os.listdir(f"{DATA_DIR}/streams")) if os.path.isdir(f"{DATA_DIR}/streams") else []
assert STREAM in streams, (
    f"No Stream {STREAM} data in {DATA_REPO} yet (found {streams}). Stage it locally with "
    f"scripts/hf_stage.py --stream {STREAM} first.")
print("streams:", streams, "| tooling:", sorted(os.listdir(TOOLING)))
""",
        title="Authenticate and download",
    ),
    code(
        """
#@title Verify manifest SHA-256 { display-mode: "form" }
import hashlib, pathlib
manifest = json.loads(pathlib.Path(DATA_DIR, f"manifest-{STREAM}.json").read_text(encoding="utf-8"))
root = pathlib.Path(DATA_DIR).resolve()
bad = []
for rel, digest in manifest["files"].items():
    if not isinstance(rel, str) or "\\\\" in rel or pathlib.PurePosixPath(rel).is_absolute() or ".." in pathlib.PurePosixPath(rel).parts:
        bad.append((rel, "unsafe-path"))
        continue
    p = (root / rel).resolve()
    if not p.is_relative_to(root):
        bad.append((rel, "escapes-root"))
        continue
    got = hashlib.sha256(p.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest() if p.is_file() else "missing"
    if got != digest:
        bad.append((rel, got))
extra = []
for sub, pat in ((root / "streams" / STREAM, "*.jsonl"), (root / "val", "*.jsonl")):
    if sub.is_dir():
        for p in sub.rglob(pat):
            rel = p.relative_to(root).as_posix()
            if rel not in manifest["files"]:
                extra.append(rel)
tooling_dir = root / "tooling"
if tooling_dir.is_dir() and any(k.startswith("tooling/") for k in manifest["files"]):
    for p in tooling_dir.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            rel = p.relative_to(root).as_posix()
            if rel not in manifest["files"]:
                extra.append(rel)
assert not bad, f"Manifest mismatch: {bad}"
assert not extra, f"Unlisted files in dataset snapshot: {extra}"
print(f"Manifest OK: {len(manifest['files'])} file(s), policy {manifest['policy_sha256'][:12]}")
""",
        title="Verify manifest",
    ),
    code(
        """
#@title Install the pinned training stack (keeps Colab's CUDA torch) { display-mode: "form" }
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{TOOLING}/requirements-colab.txt"], check=True)
""",
        title="Install",
    ),
    code(
        """
#@title Policy validation (no GPU) { display-mode: "form" }
subprocess.run(
    [sys.executable, "-m", "guap_code.train_sft", "--stream", STREAM, "--data-dir", DATA_DIR, "--validate-only"],
    cwd=TOOLING, check=True,
)
""",
        title="Validate",
    ),
    md(
        """
## 3. Optional: Antigravity CLI (`agy`) in this runtime

Colab ships the **Antigravity CLI**. The next cell links guap-code's `AGENTS.md` and the
`guap-code-colab` skill into `/content`, so `agy` starts with the project rules and runbook loaded.

**Open it:** `Ctrl/Cmd + Shift + P` → *Antigravity CLI*, or **Terminal** (bottom bar) → `cd /content/data/tooling && agy`.

**Example prompts:**
- *"Check the GPU and memory, then validate Stream A data against the guap-code policy."*
- *"Watch /content/train.log and tell me seconds/step, loss trend and estimated time remaining."*
- *"The run hit CUDA OOM, so apply the guap-code-colab troubleshooting order and restart with --resume."*
- *"Summarize run_metrics.json and provenance.json for this run."*

> **Never** ask `agy` to write or edit training data. Its outputs are proprietary-model outputs, which both streams forbid. Use it to run, watch, debug and report.
"""
    ),
    code(
        """
#@title Prepare the agy workspace { display-mode: "form" }
for name in ("AGENTS.md", ".agents"):
    src, dst = f"{TOOLING}/{name}", f"/content/{name}"
    if os.path.exists(src) and not os.path.lexists(dst):
        os.symlink(src, dst)
print("agy workspace ready:", [n for n in ("AGENTS.md", ".agents") if os.path.lexists(f"/content/{n}")])
print("Open: Ctrl/Cmd+Shift+P -> Antigravity CLI, or Terminal -> cd /content/data/tooling && agy")
""",
        title="Prepare agy",
    ),
    md("## 4. Train"),
    code(
        """
#@title Train (checkpoints stream to the private HF model repo) { display-mode: "form" }
import pathlib, shlex
metrics_path = pathlib.Path(f"/content/outputs/{RUN_NAME}/final/run_metrics.json")
if metrics_path.exists():
    metrics_path.unlink()
cmd = [
    sys.executable, "-m", "guap_code.train_sft",
    "--stream", STREAM, "--data-dir", DATA_DIR, "--model", MODEL,
    "--max-seq-length", str(MAX_SEQ_LENGTH), "--max-steps", str(MAX_STEPS),
    "--batch-size", str(BATCH), "--grad-accum", str(GRAD_ACCUM),
    "--run-name", RUN_NAME, "--hub-model-repo", MODEL_REPO,
    "--output-dir", "/content/outputs",
]
if LOAD_IN_4BIT:
    cmd.append("--load-in-4bit")
if RESUME:
    cmd.append("--resume")
if EXPORT_GGUF:
    cmd.append("--export-gguf")
print(" ".join(shlex.quote(c) for c in cmd))
with open("/content/train.log", "w", encoding="utf-8") as log_fh:
    proc = subprocess.Popen(cmd, cwd=TOOLING, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        log_fh.write(line)
    rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"train_sft failed with exit code {rc}; see /content/train.log")
""",
        title="Train",
    ),
    code(
        """
#@title Results and compute-unit calibration { display-mode: "form" }
CU_BALANCE_AFTER = 0.0  #@param {type:"number"}
metrics_path = pathlib.Path(f"/content/outputs/{RUN_NAME}/final/run_metrics.json")
assert metrics_path.exists(), "No run_metrics.json: check /content/train.log (or ask agy to diagnose it)."
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
hours = (time.time() - NOTEBOOK_T0) / 3600
used = CU_BALANCE_BEFORE - CU_BALANCE_AFTER if CU_BALANCE_BEFORE and CU_BALANCE_AFTER else None
calib = {**metrics, "notebook_hours": round(hours, 3), "cu_used": used,
         "cu_per_hour": round(used / hours, 2) if used else None,
         "cu_per_100_steps": round(used / max(1, metrics["steps"]) * 100, 2) if used else None}
print(json.dumps(calib, indent=2))
pathlib.Path("/content/outputs/calibration.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="/content/outputs/calibration.json",
                    path_in_repo=f"runs/{RUN_NAME}/calibration.json", repo_id=MODEL_REPO)
print(f"Uploaded: https://huggingface.co/{MODEL_REPO}/tree/main/runs/{RUN_NAME}")
""",
        title="Results",
    ),
    md(
        """
## 5. Optional: advisory-upgrade check (A100 / H100 / G4 only)

`transformers` is already bumped to `5.25.0` and `accelerate` to `1.15.0` (clearing Dependabot alert `GHSA-4j2p-28q2-5m79`
range `<= 1.14.0`; `train_sft.py` also enforces `*.index.json` `weight_map` path-traversal checks because upstream
closed `huggingface/accelerate#4067` as won't-fix). Use this cell to verify newer releases in an isolated venv with a
real 2-step train (no hub push) before bumping `requirements-colab.txt`.
"""
    ),
    code(
        """
#@title Advisory-upgrade 2-step train (isolated venv) { display-mode: "form" }
RUN_UPGRADE_CHECK = False  #@param {type:"boolean"}
if RUN_UPGRADE_CHECK:
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "/content/venv-up"], check=True)
    subprocess.run(
        ["/content/venv-up/bin/pip", "install", "-q", "-r", f"{TOOLING}/requirements-colab.txt",
         "transformers>=5.25.0", "accelerate>=1.15.0"],
        check=True,
    )
    subprocess.run(
        ["/content/venv-up/bin/python", "-m", "guap_code.train_sft",
         "--stream", STREAM, "--data-dir", DATA_DIR, "--model", MODEL,
         "--max-steps", "2", "--train-limit", "20", "--max-seq-length", "2048",
         "--run-name", "upgrade-check", "--output-dir", "/content/outputs-up"],
        cwd=TOOLING, check=True,
    )
else:
    print("Skipped (set RUN_UPGRADE_CHECK to run).")
""",
        title="Upgrade check",
    ),
    md("## 6. Finish"),
    code(
        """
#@title Clean up and release the GPU { display-mode: "form" }
for p in ("/content/.hf_token",):
    if os.path.exists(p):
        os.remove(p)
print("Removed local token file. Adapters, checkpoints and calibration are in", MODEL_REPO)
if AUTO_DISCONNECT:
    from google.colab import runtime
    runtime.unassign()   # stops compute-unit usage immediately
else:
    print("Runtime still attached: Runtime > Disconnect and delete runtime when you're done to stop CU usage.")
""",
        title="Finish",
    ),
]


NOTEBOOKS = {"colab_sft.ipynb": SFT_CELLS}


def render(cells: list[dict]) -> str:
    return json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    NB_DIR.mkdir(exist_ok=True)
    stale = []
    for name, cells in NOTEBOOKS.items():
        path = NB_DIR / name
        text = render(cells)
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(REPO_ROOT)}")
    if stale:
        print(f"STALE notebooks (run scripts/build_notebooks.py): {stale}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
