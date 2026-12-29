# Workspace Rules: `guap-code`

Sibling of the private companion repository `guap-ai`. Trains open-weight code-analysis models on Colab; ships GGUF to its local `llama.cpp` stack.

## 1. Provenance & ToS (fail closed)
- `config/tos-policy.json` must stay a **strict superset** of `guap-ai/antigravity/config/tos-policy.json`: run `python scripts/check_policy_parity.py`. Change shared denylists in guap-ai first, then mirror them here.
- Every training record must pass `guap_code.policy.validate_record(obj, policy, stream)`. Record classes: `human_open_source`, `guap_mcp_schema_synthesis`, `self_generated_verified` (allowlisted student generator + allowlisted tool verifier + `verdict: "pass"`), `open_weight_distill` (**Stream B only**, allowlisted teacher + matching `teacher_license`).
- Never use outputs of Gemini, Antigravity, Claude, GPT, Grok or other proprietary models, and never use Google Workspace data. Never use Colab's Gemini features to generate or label data.
- A source in `config/sources.json` may only be ingested once `license_verified: true` and `license_evidence` is filled in. Sources on the `avoid` list are never ingested.

## 2. Colab & data transport
- **No Google Drive.** `/content/drive` and `MyDrive` are forbidden training paths, and the notebook asserts Drive is not mounted. Data and tooling come only from the private HF dataset repo `adpaolucci/guap-code-data` (`scripts/hf_stage.py`, which refuses public repos); checkpoints go to private model repos `adpaolucci/guap-code-<A|B>-<size>`.
- HF auth on Colab comes only from the `HF_TOKEN` Colab Secret. Never write tokens into notebooks or the repo.
- Edit notebooks through `scripts/build_notebooks.py`, never by hand; CI checks `--check`.
- Keep Colab's CUDA torch. Pins in `requirements-colab.txt` mirror guap-ai's reviewed stack. Before bumping them, re-check `gh api advisories` and run the notebook's real 2-step upgrade cell.
- Budget compute units from the measured `calibration.json`, not guesses. Units expire after 90 days, so prefer steady weekly runs.
- Prefer headless runs via `scripts/colab_launch.py` (Colab CLI pinned to `google-colab-cli==0.8.1`). Never call `colab drivemount`. Always pass `--max-hours` (and `--max-cu` for long runs), and launch it as a background command with a bounded notification timeout. If a launcher dies, check `colab sessions` and `colab stop` any orphaned session so idle GPUs don't burn compute units. Never re-mint ADC for Colab (it would replace the Data Agent Kit credentials); use the CLI's own oauth2 login.

## 3. Streams & evaluation
- Stream A and Stream B models are trained, versioned and published separately, then scored on the same eval suite. Deduplicate all training data against eval sets (PrimeVul, Multi-SWE-bench, CWEval, time-split clippy).

## 3a. Antigravity CLI inside Colab
- When `agy` runs in a Colab terminal, follow `.agents/skills/guap-code-colab/SKILL.md`. It may run, watch, debug and report on training. It must **never** author, edit or label training data, or set provenance fields (`record_class`, `generator`, `teacher_model`, `verdict`), because its outputs are proprietary-model outputs.
- The notebook links `AGENTS.md` and `.agents/` into `/content`. Keep the skill and these rules free of personal host paths, since they ship inside the HF tooling bundle.

## 4. Repo hygiene
- Tests: `python -m unittest discover -s tests -v` (stdlib only).
- Never `git push` without explicit user approval. Release tags follow GUAP `YYYY.MM.DD-<h4>`.
- Andrew Paolucci is never described as an "engineer" in docs or metadata.
