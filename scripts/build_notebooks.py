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


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "machine_shape": "hm", "gpuType": "A100"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


SFT_CELLS = [
    md(
        """
# guap-code: Colab SFT run (Stream A / B)

Trains a Gemma 4 LoRA for code analysis on a Colab GPU. **Pilot mode** (default `MAX_STEPS=200`) also
calibrates compute-unit (CU) cost per GPU type so later runs can be budgeted from measured numbers.

**Rules (enforced in code):**
- Do **not** mount Google Drive. Data and tooling come from the private HF dataset repo; checkpoints go to a private HF model repo.
- Do **not** use Colab's Gemini features to generate or label training data (no proprietary-model distillation).
- Stream A and Stream B are trained and published as **separate** model repos for cross-verification.

**Before running:** add a Colab Secret named `HF_TOKEN` (key icon in the left sidebar) with a fine-grained
token that has write access to your `guap-code-*` repos, and enable notebook access for it.
Then pick a GPU runtime (A100 / H100 / G4 preferred) and note your CU balance under *Runtime > View resources*.
"""
    ),
    code(
        """
#@title Run parameters
STREAM = "A"  #@param ["A", "B"]
RUN_NAME = "pilot-e4b"  #@param {type:"string"}
DATA_REPO = "adpaolucci/guap-code-data"  #@param {type:"string"}
MODEL = "unsloth/gemma-4-E4B-it"  #@param {type:"string"}
SIZE_TAG = "e4b"  #@param ["e4b", "12b"]
MAX_STEPS = 200  #@param {type:"integer"}
MAX_SEQ_LENGTH = 8192  #@param {type:"integer"}
LOAD_IN_4BIT = False  #@param {type:"boolean"}
RESUME = True  #@param {type:"boolean"}
EXPORT_GGUF = False  #@param {type:"boolean"}
CU_BALANCE_BEFORE = 0.0  #@param {type:"number"}
MODEL_REPO = f"adpaolucci/guap-code-{STREAM}-{SIZE_TAG}"
print(MODEL_REPO)
"""
    ),
    code(
        """
#@title Guards: no Google Drive, GPU check
import json, os, subprocess, time
assert not os.path.ismount("/content/drive"), (
    "Google Drive is mounted. guap-code forbids Drive as a training-data path: "
    "Runtime > Disconnect and delete runtime, then re-run without mounting Drive."
)
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print("GPU:", gpu or "NONE")
assert gpu, "No GPU runtime attached (Runtime > Change runtime type)."
if any(k in gpu for k in ("T4", "L4")) and not LOAD_IN_4BIT:
    LOAD_IN_4BIT = True
    MAX_SEQ_LENGTH = min(MAX_SEQ_LENGTH, 4096)
    print("Small GPU detected: switching to QLoRA (4-bit) and capping context at 4096.")
NOTEBOOK_T0 = time.time()
"""
    ),
    code(
        """
#@title Hugging Face auth (Colab Secrets) + fetch tooling and data (no Drive)
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
from huggingface_hub import snapshot_download
DATA_DIR = snapshot_download(
    DATA_REPO, repo_type="dataset", local_dir="/content/data",
    allow_patterns=[f"streams/{STREAM}/*", "val/*", "tooling/**", f"manifest-{STREAM}.json"],
)
TOOLING = f"{DATA_DIR}/tooling"
print(os.listdir(DATA_DIR))
"""
    ),
    code(
        """
#@title Verify manifest SHA-256 (LF-normalized)
import hashlib, pathlib
manifest = json.loads(pathlib.Path(DATA_DIR, f"manifest-{STREAM}.json").read_text())
bad = []
for rel, digest in manifest["files"].items():
    p = pathlib.Path(DATA_DIR, rel)
    got = hashlib.sha256(p.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest() if p.exists() else "missing"
    if got != digest:
        bad.append((rel, got))
assert not bad, f"Manifest mismatch: {bad}"
print(f"Manifest OK: {len(manifest['files'])} file(s), policy {manifest['policy_sha256'][:12]}")
"""
    ),
    code(
        """
#@title Install pinned training stack (keeps Colab's CUDA torch)
!pip install -q -r {TOOLING}/requirements-colab.txt
"""
    ),
    code(
        """
#@title Policy validation only (no GPU)
!cd {TOOLING} && python -m guap_code.train_sft --stream {STREAM} --data-dir {DATA_DIR} --validate-only
"""
    ),
    code(
        """
#@title Train (checkpoints stream to the private HF model repo)
flags = f"--stream {STREAM} --data-dir {DATA_DIR} --model {MODEL} --max-seq-length {MAX_SEQ_LENGTH} "
flags += f"--max-steps {MAX_STEPS} --run-name {RUN_NAME} --hub-model-repo {MODEL_REPO} --output-dir /content/outputs "
flags += ("--load-in-4bit " if LOAD_IN_4BIT else "") + ("--resume " if RESUME else "") + ("--export-gguf " if EXPORT_GGUF else "")
!cd {TOOLING} && python -m guap_code.train_sft {flags}
"""
    ),
    code(
        """
#@title Compute-unit calibration (enter balance after the run from Runtime > View resources)
CU_BALANCE_AFTER = 0.0  #@param {type:"number"}
metrics = json.loads(pathlib.Path(f"/content/outputs/{RUN_NAME}/final/run_metrics.json").read_text())
hours = (time.time() - NOTEBOOK_T0) / 3600
used = CU_BALANCE_BEFORE - CU_BALANCE_AFTER if CU_BALANCE_BEFORE and CU_BALANCE_AFTER else None
calib = {**metrics, "notebook_hours": round(hours, 3), "cu_used": used,
         "cu_per_hour": round(used / hours, 2) if used else None,
         "cu_per_100_steps": round(used / max(1, metrics["steps"]) * 100, 2) if used else None}
print(json.dumps(calib, indent=2))
pathlib.Path("/content/outputs/calibration.json").write_text(json.dumps(calib, indent=2))
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="/content/outputs/calibration.json",
                    path_in_repo=f"runs/{RUN_NAME}/calibration.json", repo_id=MODEL_REPO)
"""
    ),
    md(
        """
## Optional: advisory-upgrade check (A100/H100/G4 only)

guap-ai holds `transformers==5.5.4` / `accelerate==1.14.0` (below the patched releases) only because the
fixed versions do not fit Gemma 4 E4B on an 8 GB laptop GPU. This cell re-tests the patched releases in an
isolated venv with a real 2-step train. Report the result before bumping `requirements-colab.txt`.
"""
    ),
    code(
        """
#@title Advisory-upgrade 2-step train (isolated venv, no hub push)
!python -m venv --system-site-packages /content/venv-up
!/content/venv-up/bin/pip install -q -r {TOOLING}/requirements-colab.txt "transformers>=5.10.0" "accelerate>=1.15.0"
!cd {TOOLING} && /content/venv-up/bin/python -m guap_code.train_sft --stream {STREAM} --data-dir {DATA_DIR} --model {MODEL} --max-steps 2 --train-limit 20 --max-seq-length 2048 --run-name upgrade-check --output-dir /content/outputs-up
"""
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
