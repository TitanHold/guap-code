"""NOTICE.txt + LICENSE writer for guap-code model artifacts (Apache-2.0 Section 4)."""

from __future__ import annotations

from pathlib import Path

APACHE_LICENSE_PATH = Path(__file__).resolve().parents[1] / "licenses" / "Apache-2.0.txt"


def write_model_notice(out_dir: Path, base_model: str, stream: str, run: str, datasets: dict[str, str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_lines = "".join(f"  - {sid}: {lic}\n" for sid, lic in sorted(datasets.items())) or "  - (none recorded)\n"
    lower = base_model.lower()
    if "gemma-4" in lower:
        header = (
            "Model Derivative Notice (Apache License 2.0)\n"
            f"Base Model: {base_model}\n"
            "Upstream Copyright: Copyright Google LLC\n"
            "License: Apache License, Version 2.0 (full text in LICENSE alongside this file)\n\n"
        )
    else:
        header = f"Model Derivative Notice\nBase Model: {base_model}\n\n"
    stream_note = (
        "Stream A (verified): no teacher-model outputs; human open-source, GUAP deterministic synthesis, "
        "and tool-verified self-generated data only.\n"
        if stream == "A"
        else "Stream B (distill): Stream A data plus allowlisted open-weight teacher distillation (teachers listed below).\n"
    )
    body = (
        header
        + "Modification Notice (Apache-2.0 Section 4(b)):\n"
        + f"Modified in guap-code via Unsloth LoRA fine-tuning (run={run}).\n"
        + stream_note
        + "Zero Google Gemini, Antigravity, proprietary-model, or Google Workspace user data was used in training.\n\n"
        + "Training Data Attribution (source_id: license):\n"
        + data_lines
    )
    if "gemma-4" in lower and APACHE_LICENSE_PATH.exists():
        (out_dir / "LICENSE").write_text(APACHE_LICENSE_PATH.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    path = out_dir / "NOTICE.txt"
    path.write_text(body, encoding="utf-8", newline="\n")
    return path
