import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from guap_code import policy as P  # noqa: E402

POL = P.Policy.load()


def human(**kw):
    rec = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
           "metadata": {"source_id": "rust-lang/rust-clippy:tests/ui", "license": "MIT-OR-Apache-2.0"}}
    rec["metadata"].update(kw)
    return rec


class PolicyTests(unittest.TestCase):
    def test_human_record_allowed_in_both_streams(self):
        for s in ("A", "B"):
            self.assertEqual(P.validate_record(human(), POL, s), [])

    def test_missing_provenance_rejected(self):
        rec = {"messages": [{"role": "user", "content": "q"}]}
        self.assertTrue(P.validate_record(rec, POL, "A"))

    def test_unlisted_license_rejected(self):
        self.assertTrue(P.validate_record(human(license="Proprietary"), POL, "A"))

    def test_new_code_licenses_allowed(self):
        for lic in ("Apache-2.0-WITH-LLVM-exception", "NIST-PD", "BSD-3-Clause"):
            self.assertEqual(P.validate_record(human(license=lic), POL, "A"), [], lic)

    def test_proprietary_provenance_rejected(self):
        for bad in ("claude-3-5-sonnet", "gpt-4o", "gpt-4.1", "chatgpt", "gemini-2.5-pro", "antigravity", "grok-4"):
            errs = P.validate_record(human(teacher_model=bad, teacher_license="MIT"), POL, "B")
            self.assertTrue(any("forbidden provenance" in e for e in errs), bad)
        top_bad = {"messages": [{"role": "user", "content": "q"}], "verifier": "claude-eval", "provenance": "gemini-gen"}
        top_errs = P.validate_record(top_bad, POL, "A")
        self.assertTrue(any("verifier" in e for e in top_errs))
        self.assertTrue(any("provenance" in e for e in top_errs))

    def test_self_generated_requires_verifier_pass(self):
        ok = human(generator="unsloth/gemma-4-E4B-it", verifier="cargo-clippy", verdict="pass")
        self.assertEqual(P.validate_record(ok, POL, "A"), [])
        self.assertTrue(P.validate_record(human(generator="gemma-4-e4b", verifier="cargo-clippy", verdict="fail"), POL, "A"))
        self.assertTrue(P.validate_record(human(generator="gemma-4-e4b", verifier="vibes", verdict="pass"), POL, "A"))
        self.assertTrue(P.validate_record(human(generator="qwen3-8b", verifier="cargo-check", verdict="pass"), POL, "A"))
        # Untrusted org namespaces must not match unanchored substring `/gemma-4`.
        self.assertTrue(P.validate_record(human(generator="untrusted/gemma-4-proprietary", verifier="cargo-clippy", verdict="pass"), POL, "A"))

    def test_distill_only_in_stream_b(self):
        rec = human(teacher_model="deepseek-ai/DeepSeek-R1", teacher_license="MIT")
        self.assertEqual(P.record_class(rec, POL), P.DISTILL)
        self.assertEqual(P.validate_record(rec, POL, "B"), [])
        errs = P.validate_record(rec, POL, "A")
        self.assertTrue(any("not allowed in stream A" in e for e in errs))

    def test_distill_teacher_allowlist_and_license(self):
        self.assertTrue(P.validate_record(human(teacher_model="some/unknown-model", teacher_license="MIT"), POL, "B"))
        self.assertTrue(P.validate_record(human(teacher_model="deepseek-ai/DeepSeek-R1", teacher_license="Apache-2.0"), POL, "B"))
        # Unanchored prefix without delimiter boundary must be rejected.
        self.assertTrue(P.validate_record(human(teacher_model="deepseek-ai/DeepSeek-R1evil", teacher_license="MIT"), POL, "B"))
        self.assertEqual(P.validate_record(human(teacher_model="deepseek-ai/DeepSeek-R1-Distill", teacher_license="MIT"), POL, "B"), [])

    def test_explicit_record_class_cannot_dodge_stream(self):
        rec = human(record_class="open_weight_distill", teacher_model="deepseek-ai/DeepSeek-R1", teacher_license="MIT")
        self.assertTrue(P.validate_record(rec, POL, "A"))
        self.assertTrue(P.validate_record(human(record_class="made_up"), POL, "A"))
        # Explicit guap_mcp_schema_synthesis cannot mask teacher_model or generator.
        spoofed = {
            "tools": [{"type": "function", "function": {"name": "x"}}],
            "messages": [{"role": "user", "content": "q"}],
            "metadata": {"record_class": P.GUAP_SYNTH, "source_id": P.GUAP_SYNTH, "teacher_model": "some/teacher"},
        }
        self.assertTrue(P.validate_record(spoofed, POL, "A"))

    def test_guap_synthetic_records(self):
        # Tool-calling records without explicit source_id/provenance must be rejected.
        implicit = {"tools": [{"type": "function", "function": {"name": "x"}}],
                    "messages": [{"role": "user", "content": "q"}]}
        self.assertNotEqual(P.record_class(implicit, POL), P.GUAP_SYNTH)
        self.assertTrue(P.validate_record(implicit, POL, "A"))
        # Explicit provenance/source_id passes.
        explicit = {"provenance": P.GUAP_SYNTH,
                    "tools": [{"type": "function", "function": {"name": "x"}}],
                    "messages": [{"role": "user", "content": "q"}]}
        self.assertEqual(P.record_class(explicit, POL), P.GUAP_SYNTH)
        self.assertEqual(P.validate_record(explicit, POL, "A"), [])
        # Conflicting license or source_id on explicit GUAP_SYNTH is rejected.
        bad_lic = dict(explicit, metadata={"record_class": P.GUAP_SYNTH, "license": "Proprietary"})
        self.assertTrue(P.validate_record(bad_lic, POL, "A"))

    def test_forbidden_paths(self):
        for bad in ("/content/drive/MyDrive/train.jsonl", "G:/My Drive/x.jsonl",
                    "C:/Users/u/.gemini/antigravity/brain/1/transcript.jsonl"):
            self.assertTrue(P.validate_path(bad, POL), bad)
        self.assertEqual(P.validate_path("data/clippy.jsonl", POL), [])

    def test_unknown_stream_raises(self):
        with self.assertRaises(ValueError):
            P.validate_record(human(), POL, "C")

    def test_validate_jsonl_and_attributions(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.jsonl"
            recs = [human(), human(teacher_model="deepseek-ai/DeepSeek-R1", teacher_license="MIT")]
            f.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            self.assertFalse(P.validate_jsonl(f, POL, "A")["ok"])
            rep = P.validate_jsonl(f, POL, "B")
            self.assertTrue(rep["ok"], rep["errors"])
            self.assertEqual(rep["classes"], {P.HUMAN: 1, P.DISTILL: 1})
            attr = P.collect_attributions(recs, POL)
            self.assertEqual(attr["teacher:deepseek-ai/DeepSeek-R1"], "MIT")

    def test_sha256_lf_is_eol_agnostic(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(b"x\r\ny\r\n")
            b.write_bytes(b"x\ny\n")
            self.assertEqual(P.sha256_lf(a), P.sha256_lf(b))

    def test_validate_jsonl_malformed_json_reports_error(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.jsonl"
            bad.write_text("{not valid json\n", encoding="utf-8")
            rep = P.validate_jsonl(bad, POL, "A")
            self.assertFalse(rep["ok"])
            self.assertTrue(any("failed to parse JSONL" in e for e in rep["errors"]))


if __name__ == "__main__":
    unittest.main()
