"""Chat-template helpers for assistant-only loss masking.

Ported from guap-ai `llama/scripts/finetune_unsloth.py` (detect_chat_template_parts /
render_record_with_template) so the Colab trainer has no dependency on the guap-ai tree.
Keep behaviour in sync when either side changes.
"""

from __future__ import annotations

import json
import warnings
from typing import Any


def _lcp(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def detect_chat_template_parts(tokenizer: Any) -> tuple[str, str]:
    """Infer (instruction_part, response_part) via differential multi-turn probes.

    Preserves multi-line response prefixes such as Gemma 4 `<|turn>model\\n<|thought>\\n<thought|>\\n`.
    """
    u, a, u2 = "__GUAP_USER__", "__GUAP_ASST__", "__GUAP_USER_2__"
    probe_user = [{"role": "user", "content": u}]
    probe_pair = probe_user + [{"role": "assistant", "content": a}]
    probe_three = probe_pair + [{"role": "user", "content": u2}]

    pair = tokenizer.apply_chat_template(probe_pair, tokenize=False, add_generation_prompt=False)
    ui, ai = pair.find(u), pair.find(a)
    if ui == -1 or ai == -1:
        raise ValueError("Unable to detect user/assistant markers in tokenizer chat template")

    resp = ""
    try:
        only_user = tokenizer.apply_chat_template(probe_user, tokenize=False, add_generation_prompt=False)
        cut = _lcp(only_user, pair)
        if ui + len(u) <= cut < ai:
            resp = pair[cut:ai].lstrip("\r\n")
    except Exception:
        pass
    if not resp:
        after_user = pair[ui + len(u) : ai]
        for end_tok in ("<turn|>", "<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>"):
            pos = after_user.find(end_tok)
            if pos != -1 and after_user[pos + len(end_tok) :].lstrip("\r\n"):
                resp = after_user[pos + len(end_tok) :].lstrip("\r\n")
                break
        if not resp:
            a_nl = pair.rfind("\n", 0, ai)
            a_prev = pair.rfind("\n", 0, max(0, a_nl))
            resp = pair[a_prev + 1 : ai] if a_prev != -1 else pair[:ai]

    instr = ""
    try:
        three = tokenizer.apply_chat_template(probe_three, tokenize=False, add_generation_prompt=False)
        u2i = three.find(u2)
        cut = _lcp(pair, three)
        if u2i != -1 and ai + len(a) <= cut < u2i:
            instr = three[cut:u2i].lstrip("\r\n")
    except Exception:
        pass
    if not instr:
        u_nl = pair.rfind("\n", 0, ui)
        u_prev = pair.rfind("\n", 0, max(0, u_nl))
        if u_prev != -1:
            instr = pair[u_prev + 1 : ui]
        else:
            inner = getattr(tokenizer, "tokenizer", None)
            bos = getattr(tokenizer, "bos_token", None) or (getattr(inner, "bos_token", None) if inner else None) or ""
            prefix = pair[:ui]
            instr = prefix[len(bos) :] if bos and prefix.startswith(bos) else prefix
    return instr, resp


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        m = dict(m)
        tcs = m.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            fixed = []
            for tc in tcs:
                tc = dict(tc)
                fn = dict(tc.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        pass
                tc["function"] = fn
                fixed.append(tc)
            m["tool_calls"] = fixed
        out.append(m)
    return out


def _chatml(record: dict[str, Any]) -> str:
    return "".join(f"<|im_start|>{m.get('role')}\n{m.get('content') or ''}<|im_end|>\n" for m in record["messages"])


def render_record(record: dict[str, Any], tokenizer: Any) -> str:
    """Render a chat/tool-calling record with the model's native Jinja chat template."""
    messages = _normalize_messages(record["messages"])
    tools = record.get("tools")
    has_tools = isinstance(tools, list) and bool(tools)
    has_tool_calls = any(isinstance(m.get("tool_calls"), list) and bool(m["tool_calls"]) for m in messages)
    inner = getattr(tokenizer, "tokenizer", None)
    candidates = [tokenizer] + ([inner] if inner is not None else [])
    last_err: Exception | None = None
    if has_tools:
        for tok in candidates:
            try:
                return tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=False)
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Failed to render tool-calling record with native chat template: {last_err}") from last_err
    for tok in candidates:
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception as exc:
            last_err = exc
    if has_tool_calls:
        raise RuntimeError(f"Failed to render record containing tool_calls with native chat template: {last_err}") from last_err
    warnings.warn(f"Native chat template failed ({last_err}); falling back to plain ChatML.", RuntimeWarning, stacklevel=2)
    return _chatml(record)
