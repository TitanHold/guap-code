# guap-code

Open-weight **code-analysis** models for GUAP, starting with Rust and covering C/C++, Python, TS/JS, Java and Go.
Tasks: explaining compiler/clippy diagnostics and proposing fixes, security review (CWE / RustSec), diff and PR review, and refactoring.

Models are trained on **Google Colab** GPUs (Google AI Ultra plan), with data moved through **private Hugging Face repos** (never Google Drive). They ship as **GGUF** files for the containable local `llama.cpp` stack used by [guap-ai](../guap-ai).

## Two training streams (cross-verification)

| Stream | Data allowed | Model repos |
|---|---|---|
| **A: verified** | Human open-source data (allowlisted licenses), GUAP deterministic synthesis, and **self-generated** data (Gemma 4 student) kept only when a tool verifier passes | `adpaolucci/guap-code-A-<size>` |
| **B: distill** | Everything in A **plus** allowlisted **open-weight teacher** outputs (e.g. DeepSeek-R1, MIT) | `adpaolucci/guap-code-B-<size>` |

Both streams use the same evals, so we can measure whether open-weight distillation actually helps. A model may never train on another stream's data; `guap_code/policy.py` enforces this for every record, both at staging time and again on Colab.

Proprietary-model outputs (Gemini, Claude, GPT, Grok, …) and Google Workspace data are **never** allowed in either stream.

## Layout

```
config/tos-policy.json     Superset of guap-ai's policy + record classes + streams
config/sources.json        Data-source registry (license_verified gate, priorities, eval-only, avoid list)
guap_code/policy.py        Stream-aware provenance validator (stdlib only)
guap_code/train_sft.py     Colab Unsloth LoRA SFT trainer (HF checkpoint streaming + resume)
guap_code/chat_template.py Assistant-only loss delimiter detection (ported from guap-ai)
guap_code/notice.py        NOTICE.txt + Apache-2.0 LICENSE for model artifacts
scripts/hf_stage.py        Validate + secret-scan + upload data/tooling to a private HF dataset repo
scripts/check_policy_parity.py  Check that the policy is still a superset of guap-ai's
scripts/build_notebooks.py Generates notebooks/*.ipynb from source
notebooks/colab_sft.ipynb  Colab SFT run + compute-unit calibration
```

## Quick start

```powershell
# 1. Local checks
python -m unittest discover -s tests -v
python scripts/check_policy_parity.py

# 2. Stage data (dry run first). Uses guap-ai's secret scanner from the sibling repo.
$py = "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe"   # has huggingface_hub
& $py scripts/hf_stage.py --stream A --inputs <file.jsonl> --dry-run
& $py scripts/hf_stage.py --stream A --inputs <file.jsonl>

# 3. Open notebooks/colab_sft.ipynb in Colab, add the HF_TOKEN Colab Secret, pick an A100/H100/G4 runtime, run all.
```

## Roadmap

1. **Pilot:** 200-step E4B SFT to measure compute units per hour on each GPU type.
2. **Data collectors** (priority 1): rustc `tests/ui`, clippy `tests/ui`, RustSec; then clang-tidy, Ruff, ESLint, go vet, CodeQL qhelp, CVEfixes, Juliet, CommitPackFT.
3. **SFT** for both streams × {E4B, 12B}.
4. **RL** (GRPO) with verifiable rewards: compiles → clippy-clean → tests pass → sanitizer-clean, with untrusted code run in a sandbox.
5. **Evals:** PrimeVul paired, Multi-SWE-bench (Rust subset), CWEval, CyberSecEval, a time-split clippy set; A-vs-B comparison report.
6. GGUF export → guap-ai `local-models.yaml` → `guap-factory` `code_review` MCP tool (hybrid: static analyzers find candidates, the model triages, explains and fixes them).
