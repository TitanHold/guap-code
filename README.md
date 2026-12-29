# guap-code

> [!WARNING]
> **Status: Alpha — Active Development, Not Ready for Public Use.** `guap-code` is in an early Alpha stage and under active development; APIs, interfaces, and formats may change without notice and it is not yet ready for production or public use. Beta builds are planned for Q1 2027.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TitanHold/guap-code/blob/main/notebooks/colab_sft.ipynb)
[![CI](https://github.com/TitanHold/guap-code/actions/workflows/ci.yml/badge.svg)](https://github.com/TitanHold/guap-code/actions/workflows/ci.yml)

Open-weight **code-analysis** models for GUAP, starting with Rust and covering C/C++, Python, TS/JS, Java and Go.
Tasks: explaining compiler/clippy diagnostics and proposing fixes, security review (CWE / RustSec), diff and PR review, and refactoring.

Models are trained on **Google Colab** GPUs (Google AI Ultra plan), with data moved through **private Hugging Face repos** (never Google Drive). They ship as **GGUF** files for the containable local `llama.cpp` stack used by the private companion repository `guap-ai`.

## Two training streams (cross-verification)

| Stream | Data allowed | Model repos (user-configured private HF repos) |
|---|---|---|
| **A: verified** | Human open-source data (allowlisted licenses), GUAP deterministic synthesis, and **self-generated** data (Gemma 4 student) kept only when a tool verifier passes | `<HF_USER>/guap-code-A-<size>` |
| **B: distill** | Everything in A **plus** allowlisted **open-weight teacher** outputs (e.g. DeepSeek-R1, MIT) | `<HF_USER>/guap-code-B-<size>` |

Both streams use the same evals, so we can measure whether open-weight distillation actually helps. A model may never train on another stream's data; `guap_code/policy.py` enforces this for every record, both at staging time and again on Colab.

Proprietary-model outputs (Gemini, Claude, GPT, Grok, …) and Google Workspace data are **never** allowed in either stream.

## Train in Colab (recommended)

1. Click **Open In Colab** above (authorize GitHub access in Colab if prompted).
2. **Runtime > Change runtime type**: choose **H100**, **A100** or **G4**. L4 and T4 also work and switch automatically to 4-bit at 4K context.
3. Add the Colab Secret **`HF_TOKEN`** (key icon): a fine-grained token with read on your private dataset repo (`<HF_USER>/guap-code-data`) and write on your private model repos (`<HF_USER>/guap-code-*`). Turn **Notebook access** on.
4. Fill in the form (stream, `pilot`/`full`, model size, your `DATA_REPO` / `HF_OWNER` private Hugging Face repos, and starting compute-unit balance), then **Runtime > Run all**.

The notebook detects the GPU and picks a preset, verifies the data manifest, installs the pinned stack, validates every record against the stream policy, trains with checkpoints streamed to the private model repo (resume with `RESUME`), uploads `calibration.json`, and can release the runtime when it finishes (`AUTO_DISCONNECT`).

### Antigravity CLI (`agy`) in Colab

Colab ships the Antigravity CLI. The notebook's **Prepare agy** cell links this repo's [`AGENTS.md`](AGENTS.md) and the [`guap-code-colab`](.agents/skills/guap-code-colab/SKILL.md) skill into `/content`, so `agy` starts with the project rules and a runbook: GPU presets, train and resume commands, log watching, OOM troubleshooting and result reporting.

Open it with `Ctrl/Cmd+Shift+P` → *Antigravity CLI*, or **Terminal** → `cd /content/data/tooling && agy`.

> [!IMPORTANT]
> `agy` may run, watch, debug and report on training, but it must **never** write or edit training data. Its outputs are proprietary-model outputs, which both streams forbid.

## Layout

```
.agents/skills/guap-code-colab/  Antigravity CLI skill for operating training inside Colab
config/tos-policy.json     Superset of guap-ai's policy + record classes + streams
config/sources.json        Data-source registry (license_verified gate, priorities, eval-only, avoid list)
guap_code/policy.py        Stream-aware provenance validator (stdlib only)
guap_code/train_sft.py     Colab Unsloth LoRA SFT trainer (HF checkpoint streaming + resume)
guap_code/chat_template.py Assistant-only loss delimiter detection (ported from guap-ai)
guap_code/notice.py        NOTICE.txt + Apache-2.0 LICENSE for model artifacts
scripts/hf_stage.py        Validate + secret-scan + upload data/tooling to a private HF dataset repo
scripts/colab_launch.py    Headless Colab CLI run: provision GPU, train, poll, calibrate compute units, always stop
scripts/check_policy_parity.py  Check that the policy is still a superset of guap-ai's
scripts/build_notebooks.py Generates notebooks/*.ipynb from source (CI fails if it's stale)
notebooks/colab_sft.ipynb  Colab training notebook: GPU presets, policy checks, agy setup, calibration
```

## Quick start

```powershell
# 1. Local checks
python -m unittest discover -s tests -v
python scripts/check_policy_parity.py

# 2. Stage data (dry run first) into your private HF dataset repo (`--repo <HF_USER>/guap-code-data`). Uses guap-ai's secret scanner from the sibling repo when present.
$py = "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe"   # has huggingface_hub
& $py scripts/hf_stage.py --stream A --repo <HF_USER>/guap-code-data --inputs <file.jsonl> --dry-run
& $py scripts/hf_stage.py --stream A --repo <HF_USER>/guap-code-data --inputs <file.jsonl>

# 3. Train in Colab (notebook above), or headlessly with the Colab CLI (below).
```

## Headless Colab runs (Colab CLI, optional)

`scripts/colab_launch.py` drives the official [Colab CLI](https://github.com/googlecolab/google-colab-cli) (`google-colab-cli==0.8.1`). Upstream lists only Linux and macOS, but the non-interactive commands used here (`new`, `exec`, `upload`, `download`, `usage`, `stop`) run on the Windows host.

```powershell
uv tool install google-colab-cli==0.8.1          # installs ~/.local/bin/colab.exe
& "$env:USERPROFILE\.local\bin\colab.exe" sessions   # one-time browser sign-in (oauth2, token cached in OS keyring)
$py = "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe"   # needs huggingface_hub
& $py scripts/colab_launch.py --stream A --gpu A100,H100,G4,L4 --run-name pilot-e4b --max-steps 200 --max-hours 2
```

Each run records `colab usage` before, during and after into `outputs/colab/<run>/calibration.json` (compute units used per hour). `--gpu` takes a fallback order, tried in turn when Colab reports no capacity. It enforces `--max-hours` (a `timeout` on the VM plus a local deadline) and an optional `--max-cu` cap, downloads metrics, provenance and the training log, and **always runs `colab stop`** unless `--keep` is passed. The HF token is piped over `colab exec` stdin to create `/content/.hf_token` atomically with mode `0600` (avoiding pre-`chmod` upload exposure), and is deleted as soon as training starts and again in `finally:`. `colab drivemount` is refused.

## Roadmap

1. **Pilot:** 200-step E4B SFT to measure compute units per hour on each GPU type.
2. **Data collectors** (priority 1): rustc `tests/ui`, clippy `tests/ui`, RustSec; then clang-tidy, Ruff, ESLint, go vet, CodeQL qhelp, CVEfixes, Juliet, CommitPackFT.
3. **SFT** for both streams × {E4B, 12B}.
4. **RL** (GRPO) with verifiable rewards: compiles → clippy-clean → tests pass → sanitizer-clean, with untrusted code run in a sandbox.
5. **Evals:** PrimeVul paired, Multi-SWE-bench (Rust subset), CWEval, CyberSecEval, a time-split clippy set; A-vs-B comparison report.
6. GGUF export → local `llama.cpp` config → hybrid code-review MCP tool (static analyzers find candidates, the model triages, explains and fixes them).
