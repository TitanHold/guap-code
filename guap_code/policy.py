"""Stream-aware training-data provenance policy for guap-code.

Mirrors guap-ai `llama/scripts/finetune_unsloth.py` provenance checks (path denylist, forbidden
provenance regex, positive source_id + license allowlist) and adds record classes and the two
isolated training streams defined in `config/tos-policy.json`:

* Stream A (verified): human open-source, GUAP deterministic synthesis, tool-verified self-generation.
* Stream B (distill): Stream A plus allowlisted open-weight teacher distillation.

Stdlib only so it runs unchanged on Windows, Linux CI, and Colab. Fails closed.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "config" / "tos-policy.json"

HUMAN = "human_open_source"
GUAP_SYNTH = "guap_mcp_schema_synthesis"
SELF_GEN = "self_generated_verified"
DISTILL = "open_weight_distill"
_KNOWN_CLASSES = (HUMAN, GUAP_SYNTH, SELF_GEN, DISTILL)


@dataclass(frozen=True)
class Policy:
    raw: dict[str, Any]
    path: Path

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Policy":
        p = Path(path) if path else DEFAULT_POLICY_PATH
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:  # fail closed: never train without the policy
            raise RuntimeError(f"Cannot load guap-code policy {p}: {exc}") from exc
        for key in (
            "forbidden_train_path_substrs",
            "forbidden_provenance_regex",
            "allowed_record_licenses",
            "guap_synthetic_source_id",
            "streams",
        ):
            if key not in raw:
                raise RuntimeError(f"guap-code policy {p} is missing required key '{key}'")
        return cls(raw=raw, path=p)

    @property
    def forbidden_path_substrs(self) -> tuple[str, ...]:
        return tuple(str(s).lower() for s in self.raw["forbidden_train_path_substrs"])

    @property
    def forbidden_provenance_re(self) -> re.Pattern[str]:
        return re.compile(self.raw["forbidden_provenance_regex"], re.IGNORECASE)

    @property
    def extra_forbidden_provenance_re(self) -> re.Pattern[str] | None:
        pat = self.raw.get("extra_forbidden_provenance_regex")
        return re.compile(pat, re.IGNORECASE) if pat else None

    @property
    def allowed_licenses(self) -> frozenset[str]:
        return frozenset(self.raw["allowed_record_licenses"])

    @property
    def guap_synthetic_source_id(self) -> str:
        return str(self.raw["guap_synthetic_source_id"])

    @property
    def allowed_self_generators(self) -> tuple[str, ...]:
        return tuple(str(s).lower() for s in self.raw.get("allowed_self_generators", []))

    @property
    def allowed_verifiers(self) -> frozenset[str]:
        return frozenset(self.raw.get("allowed_verifiers", []))

    @property
    def allowed_teachers(self) -> dict[str, str]:
        return dict(self.raw.get("allowed_open_weight_teachers", {}))

    def stream_classes(self, stream: str) -> frozenset[str]:
        streams = self.raw["streams"]
        if stream not in streams:
            raise ValueError(f"Unknown stream {stream!r}; expected one of {sorted(streams)}")
        return frozenset(streams[stream]["allowed_record_classes"])

    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _meta(obj: dict[str, Any]) -> dict[str, Any]:
    meta = obj.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _get(obj: dict[str, Any], key: str) -> Any:
    meta = _meta(obj)
    return meta.get(key) if meta.get(key) is not None else obj.get(key)


def validate_path(path: Path | str, policy: Policy, label: str = "input") -> list[str]:
    """Reject Antigravity transcripts, Google Drive / Workspace paths, and legacy worker logs."""
    p = Path(path)
    candidates = [str(p)]
    try:
        resolved = str(p.resolve())
        if resolved not in candidates:
            candidates.append(resolved)
    except OSError:
        pass
    for cand in candidates:
        norm = cand.replace("\\", "/").lower()
        for token in policy.forbidden_path_substrs:
            if token in norm:
                return [f"{label}: forbidden training input path '{p}' (matched '{token}')"]
    return []


_TRUSTED_GENERATOR_ORGS = ("unsloth/", "google/")


def _is_guap_synthetic(obj: dict[str, Any], policy: Policy) -> bool:
    sid = policy.guap_synthetic_source_id
    if _get(obj, "teacher_model") or _get(obj, "generator"):
        return False
    return obj.get("provenance") == sid or obj.get("source_id") == sid or _meta(obj).get("source_id") == sid


def _matches_prefix_boundary(value: str, prefix: str) -> bool:
    return value == prefix or value.startswith((f"{prefix}-", f"{prefix}_", f"{prefix}."))


def _is_allowed_self_generator(gen: str, allowlist: tuple[str, ...]) -> bool:
    if not gen:
        return False
    for allowed in allowlist:
        if "/" in allowed:
            if _matches_prefix_boundary(gen, allowed):
                return True
        else:
            if _matches_prefix_boundary(gen, allowed):
                return True
            if any(_matches_prefix_boundary(gen, f"{org}{allowed}") for org in _TRUSTED_GENERATOR_ORGS):
                return True
    return False


def record_class(obj: dict[str, Any], policy: Policy) -> str:
    """Classify a record. Explicit metadata.record_class is checked against provenance fields in validate_record."""
    explicit = _get(obj, "record_class")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if _get(obj, "teacher_model"):
        return DISTILL
    if _get(obj, "generator"):
        return SELF_GEN
    if _is_guap_synthetic(obj, policy):
        return GUAP_SYNTH
    return HUMAN


def validate_record(obj: Any, policy: Policy, stream: str, label: str = "record", line_no: int = 0) -> list[str]:
    """Return a list of policy violations (empty list == allowed for this stream)."""
    where = f"{label}:{line_no}"
    if not isinstance(obj, dict):
        return [f"{where}: expected JSON object record"]
    errors: list[str] = []

    # 1. Denylist: proprietary-model or Google Workspace provenance anywhere in identifying fields.
    patterns = [policy.forbidden_provenance_re] + (
        [policy.extra_forbidden_provenance_re] if policy.extra_forbidden_provenance_re else []
    )
    meta = _meta(obj)
    fields: list[tuple[str, Any]] = [
        (k, obj.get(k))
        for k in ("model", "generator", "teacher_model", "provider", "source", "source_id", "url", "verifier", "provenance")
    ]
    fields += [
        (f"metadata.{k}", meta.get(k))
        for k in ("model", "generator", "teacher_model", "provider", "source", "source_id", "url", "verifier", "provenance")
    ]
    for field, val in fields:
        if isinstance(val, str) and val.strip() and any(rx.search(val.strip()) for rx in patterns):
            errors.append(
                f"{where}: forbidden provenance in '{field}' ({val!r}): proprietary distillation and Workspace data are prohibited"
            )

    # 2. Record class must be known and allowed in this stream.
    rc = record_class(obj, policy)
    if rc not in _KNOWN_CLASSES:
        errors.append(f"{where}: unknown record_class {rc!r}")
        return errors
    if rc not in policy.stream_classes(stream):
        errors.append(f"{where}: record_class {rc!r} is not allowed in stream {stream}")

    # 3. Positive allowlist per class.
    if rc in (GUAP_SYNTH, HUMAN) and (_get(obj, "teacher_model") or _get(obj, "generator")):
        errors.append(
            f"{where}: record_class {rc!r} cannot carry 'teacher_model' or 'generator' provenance metadata"
        )

    if rc == GUAP_SYNTH:
        if not _is_guap_synthetic(obj, policy):
            errors.append(
                f"{where}: claims {GUAP_SYNTH} without explicit provenance/source_id {policy.guap_synthetic_source_id!r}"
            )
        sid = _get(obj, "source_id")
        if sid is not None and sid != policy.guap_synthetic_source_id:
            errors.append(
                f"{where}: {GUAP_SYNTH} record has conflicting source_id {sid!r}"
            )
        lic = _get(obj, "license")
        if lic is not None and (not isinstance(lic, str) or lic not in policy.allowed_licenses):
            errors.append(
                f"{where}: {GUAP_SYNTH} record has non-allowlisted license {lic!r}"
            )
        return errors

    sid, lic = _get(obj, "source_id"), _get(obj, "license")
    if not isinstance(sid, str) or not sid.strip():
        errors.append(f"{where}: missing required 'source_id'")
    if not isinstance(lic, str) or lic not in policy.allowed_licenses:
        errors.append(f"{where}: license {lic!r} for source {sid!r} is not in the open-license allowlist")

    if rc == SELF_GEN:
        gen = str(_get(obj, "generator") or "").lower()
        if not _is_allowed_self_generator(gen, policy.allowed_self_generators):
            errors.append(f"{where}: self-generated record generator {gen!r} is not an allowed student base model")
        verifier = _get(obj, "verifier")
        if verifier not in policy.allowed_verifiers:
            errors.append(f"{where}: self-generated record verifier {verifier!r} is not an allowed tool verifier")
        if _get(obj, "verdict") != "pass":
            errors.append(f"{where}: self-generated record must carry verdict 'pass' from its verifier")

    if rc == DISTILL:
        teacher = str(_get(obj, "teacher_model") or "")
        teachers = policy.allowed_teachers
        match = next((t for t in teachers if _matches_prefix_boundary(teacher, t)), None)
        if match is None:
            errors.append(f"{where}: teacher_model {teacher!r} is not an allowlisted open-weight teacher")
        elif _get(obj, "teacher_license") != teachers[match]:
            errors.append(
                f"{where}: teacher_license {_get(obj, 'teacher_license')!r} does not match allowlisted {teachers[match]!r} for {match}"
            )
    return errors


def iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as fh:
        for idx, raw in enumerate(fh, start=1):
            if raw.strip():
                yield idx, json.loads(raw)


def validate_jsonl(path: Path | str, policy: Policy, stream: str, max_errors: int = 20) -> dict[str, Any]:
    p = Path(path)
    errors = validate_path(p, policy, p.name)
    counts: dict[str, int] = {}
    records = 0
    if not errors:
        try:
            for idx, obj in iter_jsonl(p):
                records += 1
                rec_errors = validate_record(obj, policy, stream, p.name, idx)
                if rec_errors:
                    errors.extend(rec_errors)
                    if len(errors) >= max_errors:
                        break
                else:
                    rc = record_class(obj, policy)
                    counts[rc] = counts.get(rc, 0) + 1
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{p.name}: failed to parse JSONL ({exc})")
    return {"path": str(p), "stream": stream, "records": records, "classes": counts, "errors": errors, "ok": not errors}


def collect_attributions(records: Iterable[dict[str, Any]], policy: Policy) -> dict[str, str]:
    """Map source_id -> license (plus teacher attributions) for NOTICE.txt."""
    out: dict[str, str] = {}
    for obj in records:
        if not isinstance(obj, dict):
            continue
        rc = record_class(obj, policy)
        if rc == GUAP_SYNTH:
            out.setdefault(policy.guap_synthetic_source_id, "GUAP-internal deterministic synthesis (no LLM outputs)")
            continue
        sid, lic = _get(obj, "source_id"), _get(obj, "license")
        if isinstance(sid, str) and sid.strip():
            out.setdefault(sid.strip(), str(lic) if lic else "unknown")
        if rc == DISTILL:
            teacher = str(_get(obj, "teacher_model") or "")
            out.setdefault(f"teacher:{teacher}", str(_get(obj, "teacher_license") or "unknown"))
    return dict(sorted(out.items()))


def sha256_lf(path: Path | str) -> str:
    """SHA-256 over LF-normalized bytes (cross-OS manifest parity with guap-ai)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
