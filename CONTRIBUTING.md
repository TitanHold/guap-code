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

## Python, Notebook & CI Quality Standards

- **Deterministic Notebook Generation:** Never hand-edit `.ipynb` JSON; update `scripts/build_notebooks.py` and verify reproducibility via `python scripts/build_notebooks.py --check`.
- **Byte-Compilation & Cross-OS Tests:** Keep `python -m compileall -q guap_code scripts tests`, `scripts/check_policy_parity.py`, and `python -m unittest discover -s tests -v` passing on both Ubuntu and Windows.
- **Linting, Typing & Dependency Auditing:** Adopt `ruff` (`ruff check` + `ruff format --check`) and `mypy` across `guap_code/`, `scripts/`, and `tests/`, and run `pip-audit` against pinned Colab requirements (`requirements-colab.txt`).
- **GitHub Actions & Hygiene (`zizmor`):** Maintain BOM-free UTF-8 with LF endings, keep `.github/workflows/*.yml` pinned to full 40-char commit SHAs with `permissions: contents: read` and `persist-credentials: false`, retain CodeQL (`python` + `actions`), and audit workflows with `zizmor`.

## Security Issues

Do not report security vulnerabilities through public GitHub issues. Follow [`SECURITY.md`](SECURITY.md).
