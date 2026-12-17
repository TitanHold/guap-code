---
name: guap-code-colab
description: Operate guap-code training inside a Google Colab runtime with the Antigravity CLI (agy) — check the GPU, validate data against the two-stream provenance policy, launch or resume Unsloth LoRA SFT runs, watch logs, read run metrics and compute-unit calibration, export GGUF, and push results to the private Hugging Face repos. Use when agy is running in a Colab terminal next to the guap-code notebook (/content/data/tooling).
---

# guap-code in Colab (Antigravity CLI)

You are running inside a **Colab runtime** (Linux, GPU attached, working directory usually `/content`).
The guap-code tooling lives at `/content/data/tooling` (fetched from the private HF dataset
`adpaolucci/guap-code-data` by `notebooks/colab_sft.ipynb`). Read `/content/data/tooling/AGENTS.md` first.

## Hard rules (never break these)
1. **Never generate, rewrite, label, or "improve" training data.** Your outputs come from a proprietary model, and guap-code forbids proprietary-model distillation in both streams. You may run, debug, and report on training, but you never author records in `streams/`, `val/`, or any `*.jsonl` used for training. Never set `record_class`, `generator`, `teacher_model`, or `verdict` fields yourself.
2. **No Google Drive.** Never mount Drive (`drive.mount`, `colab drivemount`) or read training data from `/content/drive`. All data and tooling come from the private HF dataset; all checkpoints go to private HF model repos.
3. **Secrets:** the HF token is in the `HF_TOKEN` environment variable (from Colab Secrets) or in `/content/.hf_token`. Never print it, echo it, write it into a notebook cell, or commit it.
4. **Streams stay separate.** Stream A → `adpaolucci/guap-code-A-<size>`, Stream B → `adpaolucci/guap-code-B-<size>`. Never point a Stream A run at Stream B data, and vice versa.
5. **Compute units:** don't leave the runtime idle on an expensive GPU. When work is done, tell the user to run the notebook's *Finish* cell (or `from google.colab import runtime; runtime.unassign()`).

## Common tasks

| Task | Command (from `/content/data/tooling`) |
|---|---|
| GPU / memory | `nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv` |
| Policy check only | `python -m guap_code.train_sft --stream A --data-dir /content/data --validate-only` |
| Train (pilot) | `python -m guap_code.train_sft --stream A --data-dir /content/data --run-name pilot-e4b --hub-model-repo adpaolucci/guap-code-A-e4b --max-steps 200 --max-seq-length 8192 --resume 2>&1 \| tee /content/train.log` |
| Resume after a disconnect | Re-run the same command with `--resume` (pulls `last-checkpoint` from the HF model repo) |
| Watch a run | `tail -n 40 /content/train.log` |
| Results | `cat /content/outputs/<run>/final/run_metrics.json` and `.../provenance.json` |
| GGUF export | add `--export-gguf --quant q4_k_m` (uploads `*.gguf` + NOTICE + LICENSE to `runs/<run>/gguf`) |
| Re-check data integrity | Compare `manifest-<A\|B>.json` SHA-256 values (LF-normalized) against the files |

### GPU presets
| GPU | Flags |
|---|---|
| H100 / A100 80 GB / G4 (96 GB) | bf16 LoRA (default), `--max-seq-length 16384`, `--batch-size 2 --grad-accum 8` |
| A100 40 GB | bf16, `--max-seq-length 8192` |
| L4 / T4 | `--load-in-4bit --max-seq-length 4096` |

### Troubleshooting
- **CUDA OOM:** halve `--batch-size` and double `--grad-accum`, then lower `--max-seq-length`, then use `--load-in-4bit`.
- **`Policy validation failed`:** report the listed records to the user; do not edit the data to make it pass.
- **HF 401/403:** the `HF_TOKEN` Colab Secret is missing, lacks notebook access, or lacks write scope on the `guap-code-*` repos.
- **Unsloth/transformers import errors:** reinstall the pinned stack, `pip install -q -r requirements-colab.txt`, then restart the Python process. Never upgrade pins ad hoc; the notebook has a dedicated advisory-upgrade test cell.

## Reporting
When a run finishes, summarize: GPU, steps, wall time, seconds/step, tokens/s, peak VRAM, train/eval loss,
the HF repo path of the adapters, and (if the user entered balances) compute units per hour.
