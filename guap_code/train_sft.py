"""Colab-first Unsloth LoRA SFT trainer for guap-code (Stream A or B).

Designed for Colab A100/H100/G4 runtimes on a Google AI Ultra plan:
  * bf16 LoRA by default (``--load-in-4bit`` for T4/L4), long context (default 16K).
  * Every record is re-validated against ``config/tos-policy.json`` for the selected stream (fail closed).
  * Checkpoints stream to a private Hugging Face model repo (``hub_strategy="checkpoint"``) and
    ``--resume`` pulls ``last-checkpoint`` back, so a runtime disconnect loses at most ``--save-steps`` steps.
  * Never reads from Google Drive (``/content/drive`` is a forbidden training path).
  * Writes ``run_metrics.json`` (GPU, wall time, tokens/s) used to calibrate compute-unit budgets.

Usage (Colab):
  python -m guap_code.train_sft --stream A --data-dir /content/data \
      --hub-model-repo adpaolucci/guap-code-A-e4b --max-steps 200 --run-name pilot
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from .chat_template import detect_chat_template_parts, render_record
from .notice import write_model_notice
from .policy import Policy, collect_attributions, iter_jsonl, record_class, sha256_lf, validate_jsonl

DEFAULT_MODEL = "unsloth/gemma-4-E4B-it"
TRUSTED_MODEL_PREFIXES = ("unsloth/", "google/")
# Verified commit SHAs from Hugging Face Hub API (override via --model-revision).
PINNED_MODEL_REVISIONS: dict[str, str] = {
    "unsloth/gemma-4-E4B-it": "4e22d7e59e078e63a14f351efdc5232ed366b621",
    "unsloth/gemma-4-12b-it": "55cdba0740a9765956f49501f689a66b098feda3",
}
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
_HF_REV_RE = re.compile(r"^[0-9a-f]{40}\Z")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def validate_run_name(name: str) -> str:
    if not _RUN_NAME_RE.match(name) or ".." in name:
        raise SystemExit(f"Invalid --run-name {name!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$ without '..'")
    return name


def validate_hf_repo(repo: str, label: str = "--hub-model-repo") -> str:
    if not _HF_REPO_RE.match(repo) or ".." in repo:
        raise SystemExit(f"Invalid {label} {repo!r}: expected 'owner/name' without '..'")
    return repo


def validate_model_id(model: str, allow_untrusted: bool = False) -> str:
    if allow_untrusted:
        return model
    if Path(model).is_dir():
        return model
    if any(model.startswith(prefix) for prefix in TRUSTED_MODEL_PREFIXES) and _HF_REPO_RE.match(model) and ".." not in model:
        return model
    raise SystemExit(
        f"Refusing untrusted --model {model!r}; expected prefix in {TRUSTED_MODEL_PREFIXES} "
        "or an existing local directory (pass --allow-untrusted-model to override)."
    )


def validate_checkpoint_index_files(directory: Path) -> None:
    """Guard against CVE-2026-69112 (weight_map path traversal in sharded checkpoint *.index.json)."""
    if not directory.is_dir():
        return
    root = directory.resolve()
    for idx_path in directory.rglob("*.index.json"):
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("weight_map"), dict):
            raise RuntimeError(f"Invalid weight_map in {idx_path}: expected JSON object")
        wmap = data["weight_map"]
        for tensor, shard in wmap.items():
            if (
                not isinstance(shard, str)
                or not shard
                or "\x00" in shard
                or "/" in shard
                or "\\" in shard
                or ".." in shard
                or Path(shard).is_absolute()
            ):
                raise RuntimeError(f"Unsafe shard path {shard!r} for tensor {tensor!r} in {idx_path}")
            resolved = (idx_path.parent / shard).resolve()
            if not resolved.is_relative_to(root):
                raise RuntimeError(f"Shard path {shard!r} escapes checkpoint root {root} in {idx_path}")


def ensure_private_hf_repo(api: Any, repo_id: str) -> None:
    """Create the model repo if missing and refuse to continue if an existing repo is public."""
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id, repo_type="model")
    if not getattr(info, "private", False):
        raise SystemExit(f"Refusing to push checkpoints or artifacts: model repo {repo_id!r} is not private")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stream", choices=["A", "B"], required=True)
    p.add_argument("--data-dir", required=True, help="Directory containing streams/<A|B>/*.jsonl (and optional val/*.jsonl)")
    p.add_argument("--policy", default=None, help="Override path to tos-policy.json")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--model-revision", default=None, help="Immutable HF commit SHA (defaults to pinned SHA for known models)")
    p.add_argument("--allow-untrusted-model", action="store_true", help="Allow --model outside unsloth/ or google/")
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA (T4/L4). Default is bf16 LoRA (A100/H100/G4).")
    p.add_argument("--max-seq-length", type=int, default=16384)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=300)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--packing", action="store_true")
    p.add_argument("--no-assistant-only-loss", action="store_true")
    p.add_argument("--output-dir", default="/content/outputs")
    p.add_argument("--run-name", default="run")
    p.add_argument("--hub-model-repo", default="", help="Private HF model repo for checkpoints + final adapters")
    p.add_argument("--resume", action="store_true", help="Resume from <hub-model-repo>/last-checkpoint if present")
    p.add_argument("--export-gguf", action="store_true")
    p.add_argument("--quant", default="q4_k_m")
    p.add_argument("--validate-only", action="store_true", help="Validate data against policy and exit (no GPU)")
    return p.parse_args(argv)


def discover_files(data_dir: Path, stream: str) -> tuple[list[Path], list[Path]]:
    train = sorted((data_dir / "streams" / stream).glob("*.jsonl"))
    val = sorted((data_dir / "val").glob("*.jsonl"))
    return train, val


def validate_inputs(files: list[Path], policy: Policy, stream: str) -> dict[str, Any]:
    reports = [validate_jsonl(f, policy, stream) for f in files]
    errors = [e for r in reports for e in r["errors"]]
    return {"ok": not errors and bool(files), "files": reports, "errors": errors[:50]}


def load_records(files: list[Path], policy: Policy, stream: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in files:
        for _, obj in iter_jsonl(f):
            if record_class(obj, policy) not in policy.stream_classes(stream):  # defence in depth
                raise RuntimeError(f"{f}: record outside stream {stream} slipped past validation")
            out.append(obj)
    return out


def _pull_last_checkpoint(repo: str, out_dir: Path) -> Path | None:
    from huggingface_hub import snapshot_download  # type: ignore

    try:
        local = snapshot_download(repo_id=repo, allow_patterns=["last-checkpoint/*"], local_dir=str(out_dir / "_resume"))
    except Exception as exc:  # repo missing or no checkpoint yet
        print(f"[resume] no checkpoint pulled from {repo}: {exc}", flush=True)
        return None
    ckpt = Path(local) / "last-checkpoint"
    return ckpt if (ckpt / "trainer_state.json").exists() else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.train_limit < 0:
        raise SystemExit(f"Invalid --train-limit {args.train_limit}: must be >= 0")
    if args.val_limit < 0:
        raise SystemExit(f"Invalid --val-limit {args.val_limit}: must be >= 0")
    if args.max_seq_length <= 0:
        raise SystemExit(f"Invalid --max-seq-length {args.max_seq_length}: must be > 0")
    validate_run_name(args.run_name)
    if args.hub_model_repo:
        validate_hf_repo(args.hub_model_repo, "--hub-model-repo")
    policy = Policy.load(args.policy)
    data_dir = Path(args.data_dir)
    train_files, val_files = discover_files(data_dir, args.stream)
    if not train_files:
        raise SystemExit(f"No training files under {data_dir / 'streams' / args.stream}; refusing to train.")

    report = validate_inputs(train_files + val_files, policy, args.stream)
    print(json.dumps({"validation": {k: report[k] for k in ("ok", "errors")}}, indent=2), flush=True)
    if not report["ok"]:
        raise SystemExit("Policy validation failed (or no training files); refusing to train.")
    if args.validate_only:
        return 0

    validate_model_id(args.model, args.allow_untrusted_model)
    model_revision = args.model_revision if args.model_revision is not None else PINNED_MODEL_REVISIONS.get(args.model)
    if model_revision and not _HF_REV_RE.match(model_revision):
        raise SystemExit(f"Invalid --model-revision {model_revision!r}: expected 40-char lowercase hex commit SHA")
    if Path(args.model).is_dir():
        validate_checkpoint_index_files(Path(args.model))

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Unsloth must be imported before trl/transformers/peft for kernel patching.
    from unsloth import FastLanguageModel  # type: ignore
    from unsloth.chat_templates import train_on_responses_only  # type: ignore
    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from trl import SFTConfig, SFTTrainer  # type: ignore

    hub = bool(args.hub_model_repo)
    hf_api: Any = None
    if hub:
        from huggingface_hub import HfApi  # type: ignore

        hf_api = HfApi()
        ensure_private_hf_repo(hf_api, args.hub_model_repo)

    train_raw = load_records(train_files, policy, args.stream)
    random.Random(args.seed).shuffle(train_raw)
    if args.train_limit > 0:
        train_raw = train_raw[: args.train_limit]
    val_raw = load_records(val_files, policy, args.stream)[: args.val_limit] if val_files else []
    attributions = collect_attributions(train_raw, policy)

    out_dir = Path(args.output_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "stream": args.stream,
        "base_model": args.model,
        "model_revision": model_revision,
        "policy_sha256": policy.sha256(),
        "files": {f.relative_to(data_dir).as_posix(): sha256_lf(f) for f in train_files + val_files},
        "train_records": len(train_raw),
        "val_records": len(val_raw),
        "classes": {r["path"]: r["classes"] for r in report["files"]},
        "attributions": attributions,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8", newline="\n")

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[train] GPU={gpu} model={args.model} rev={model_revision or 'default'} 4bit={args.load_in_4bit} ctx={args.max_seq_length}", flush=True)
    from_pretrained_kw: dict[str, Any] = {
        "model_name": args.model,
        "max_seq_length": args.max_seq_length,
        "dtype": None,
        "load_in_4bit": args.load_in_4bit,
    }
    if model_revision:
        from_pretrained_kw["revision"] = model_revision
    model, tokenizer = FastLanguageModel.from_pretrained(**from_pretrained_kw)
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=LORA_TARGETS,
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    train_ds = Dataset.from_list([{"text": render_record(r, tokenizer)} for r in train_raw])
    eval_ds = Dataset.from_list([{"text": render_record(r, tokenizer)} for r in val_raw]) if val_raw else None
    n_tokens = sum(len(text_tok(t["text"]).input_ids) for t in train_ds.select(range(min(len(train_ds), 512))))
    avg_tokens = n_tokens / max(1, min(len(train_ds), 512))

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    cfg = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        prediction_loss_only=True,
        warmup_ratio=0.03,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        bf16=use_bf16,
        fp16=bool(torch.cuda.is_available() and not use_bf16),
        logging_steps=5,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=args.eval_steps if eval_ds is not None else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        packing=args.packing,
        max_length=args.max_seq_length,
        dataset_text_field="text",
        optim="adamw_8bit",
        report_to="none",
        seed=args.seed,
        push_to_hub=hub,
        hub_model_id=args.hub_model_repo or None,
        hub_strategy="checkpoint",
        hub_private_repo=True,
    )
    trainer = SFTTrainer(model=model, processing_class=text_tok, train_dataset=train_ds, eval_dataset=eval_ds, args=cfg)
    if not args.no_assistant_only_loss:
        instr, resp = detect_chat_template_parts(tokenizer)
        trainer = train_on_responses_only(trainer, instruction_part=instr, response_part=resp)

    resume_from = _pull_last_checkpoint(args.hub_model_repo, out_dir) if (args.resume and hub) else None
    if resume_from is not None:
        validate_checkpoint_index_files(resume_from)
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    wall = time.time() - t0

    final_dir = out_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    write_model_notice(final_dir, args.model, args.stream, args.run_name, attributions)
    (final_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8", newline="\n")

    steps = int(getattr(result, "global_step", 0) or trainer.state.global_step)
    seqs = steps * args.batch_size * args.grad_accum
    metrics = {
        "run": args.run_name,
        "stream": args.stream,
        "gpu": gpu,
        "model": args.model,
        "load_in_4bit": args.load_in_4bit,
        "max_seq_length": args.max_seq_length,
        "steps": steps,
        "wall_seconds": round(wall, 1),
        "seconds_per_step": round(wall / max(1, steps), 3),
        "approx_tokens_per_second": round(seqs * avg_tokens / max(1.0, wall), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if torch.cuda.is_available() else 0,
        "train_loss": getattr(result, "training_loss", None),
        "resumed_from": str(resume_from) if resume_from else None,
    }
    (final_dir / "run_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({"metrics": metrics}, indent=2), flush=True)

    if args.export_gguf:
        gguf_dir = out_dir / "gguf"
        model.save_pretrained_gguf(str(gguf_dir), text_tok, quantization_method=args.quant)
        for d in (gguf_dir, out_dir / f"{gguf_dir.name}_gguf"):
            if d.exists():
                write_model_notice(d, args.model, args.stream, args.run_name, attributions)

    if hub:
        ensure_private_hf_repo(hf_api, args.hub_model_repo)
        hf_api.upload_folder(repo_id=args.hub_model_repo, folder_path=str(final_dir), path_in_repo=f"runs/{args.run_name}")
        for d in (out_dir / "gguf_gguf", out_dir / "gguf"):
            if args.export_gguf and d.exists():
                hf_api.upload_folder(
                    repo_id=args.hub_model_repo,
                    folder_path=str(d),
                    path_in_repo=f"runs/{args.run_name}/gguf",
                    allow_patterns=["*.gguf", "NOTICE.txt", "LICENSE"],
                )
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
