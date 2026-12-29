# Contributing to `guap-code`

Thank you for your interest in contributing to `guap-code`.

## Core Invariants

1. **Provenance & ToS (Fail Closed):** Every training record and data source must comply with `config/tos-policy.json` and `config/sources.json`. Proprietary-model outputs and Google Drive / Google Workspace data are strictly forbidden.
2. **Generated Notebooks:** Edit `scripts/build_notebooks.py` and regenerate `notebooks/colab_sft.ipynb` rather than editing `.ipynb` files by hand; CI validates `python scripts/build_notebooks.py --check`.
3. **No Personal Paths or Secrets:** Keep `AGENTS.md`, `.agents/`, scripts, and docs free of personal workstation paths, credentials, and private repository references.

## Verification Before Opening a Pull Request

```bash
python -m compileall -q guap_code scripts tests
python scripts/build_notebooks.py --check
python scripts/check_policy_parity.py
python -m unittest discover -s tests -v
```

## Security Issues

Do not report security vulnerabilities through public GitHub issues. Follow [`SECURITY.md`](SECURITY.md).
