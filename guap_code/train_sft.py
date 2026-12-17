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
import time
from pathlib import Path
from typing import Any

from .chat_template import detect_chat_template_parts, render_record
from .notice import write_model_notice
from .policy import Policy, collect_attributions, iter_jsonl, record_class, sha256_lf, validate_jsonl

DEFAULT_MODEL = "unsloth/gemma-4-E4B-it"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stream", choices=["A", "B"], required=True)
    p.add_argument("--data-dir", required=True, help="Directory containing streams/<A|B>/*.jsonl (and optional val/*.jsonl)")
    p.add_argument("--policy", default=None, help="Override path to tos-policy.json")
    p.add_argument("--model", default=DEFAULT_MODEL)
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

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Unsloth must be imported before trl/transformers/peft for kernel patching.
    from unsloth import FastLanguageModel  # type: ignore
    from unsloth.chat_templates import train_on_responses_only  # type: ignore
    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from trl import SFTConfig, SFTTrainer  # type: ignore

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
        "policy_sha256": policy.sha256(),
        "files": {str(f.relative_to(data_dir)): sha256_lf(f) for f in train_files + val_files},
        "train_records": len(train_raw),
        "val_records": len(val_raw),
        "classes": {r["path"]: r["classes"] for r in report["files"]},
        "attributions": attributions,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[train] GPU={gpu} model={args.model} 4bit={args.load_in_4bit} ctx={args.max_seq_length}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_seq_length, dtype=None, load_in_4bit=args.load_in_4bit
    )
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
    hub = bool(args.hub_model_repo)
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
        fp16=not use_bf16,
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
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    wall = time.time() - t0

    final_dir = out_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    write_model_notice(final_dir, args.model, args.stream, args.run_name, attributions)
    (final_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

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
    (final_dir / "run_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": metrics}, indent=2), flush=True)

    if args.export_gguf:
        gguf_dir = out_dir / "gguf"
        model.save_pretrained_gguf(str(gguf_dir), text_tok, quantization_method=args.quant)
        for d in (gguf_dir, out_dir / f"{gguf_dir.name}_gguf"):
            if d.exists():
                write_model_notice(d, args.model, args.stream, args.run_name, attributions)

    if hub:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi()
        api.create_repo(args.hub_model_repo, private=True, exist_ok=True)
        api.upload_folder(repo_id=args.hub_model_repo, folder_path=str(final_dir), path_in_repo=f"runs/{args.run_name}")
        for d in (out_dir / "gguf_gguf", out_dir / "gguf"):
            if args.export_gguf and d.exists():
                api.upload_folder(
                    repo_id=args.hub_model_repo,
                    folder_path=str(d),
                    path_in_repo=f"runs/{args.run_name}/gguf",
                    allow_patterns=["*.gguf", "NOTICE.txt", "LICENSE"],
                )
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
