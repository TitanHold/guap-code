import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from guap_code.chat_template import detect_chat_template_parts, render_record  # noqa: E402
from guap_code.notice import write_model_notice  # noqa: E402


class FakeGemma4Tokenizer:
    """Mimics the Gemma 4 turn format closely enough to exercise delimiter detection."""

    bos_token = "<bos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None):
        out = self.bos_token
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            prefix = "<|turn>model\n<|thought>\n<thought|>\n" if role == "model" else f"<|turn>{role}\n"
            out += f"{prefix}{m['content']}<turn|>\n"
        return out


class ChatTemplateTests(unittest.TestCase):
    def test_detects_gemma4_parts(self):
        instr, resp = detect_chat_template_parts(FakeGemma4Tokenizer())
        self.assertEqual(instr, "<|turn>user\n")
        self.assertEqual(resp, "<|turn>model\n<|thought>\n<thought|>\n")

    def test_render_uses_template(self):
        rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
        self.assertIn("<|turn>model", render_record(rec, FakeGemma4Tokenizer()))

    def test_render_raises_on_tool_template_failure(self):
        class BrokenTok:
            def apply_chat_template(self, *a, **kw):
                raise ValueError("boom")
        rec = {"tools": [{"type": "function", "function": {"name": "f"}}],
               "messages": [{"role": "user", "content": "hi"}]}
        with self.assertRaises(RuntimeError):
            render_record(rec, BrokenTok())


class NoticeTests(unittest.TestCase):
    def test_gemma4_notice_and_license(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            write_model_notice(out, "unsloth/gemma-4-E4B-it", "B", "t", {"teacher:deepseek-ai/DeepSeek-R1": "MIT"})
            notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
            self.assertIn("Copyright Google LLC", notice)
            self.assertIn("Stream B", notice)
            self.assertIn("teacher:deepseek-ai/DeepSeek-R1: MIT", notice)
            self.assertIn("Apache License", (out / "LICENSE").read_text(encoding="utf-8"))

    def test_non_gemma4_does_not_copy_apache_license(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            write_model_notice(out, "example/other-model", "A", "t", {})
            self.assertFalse((out / "LICENSE").exists())


class SecurityHelperTests(unittest.TestCase):
    def test_checkpoint_index_traversal_rejected(self):
        from guap_code.train_sft import validate_checkpoint_index_files
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "../secret.safetensors"}}), encoding="utf-8"
            )
            with self.assertRaises(RuntimeError):
                validate_checkpoint_index_files(root)
            (root / "model.safetensors.index.json").write_text(json.dumps([]), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                validate_checkpoint_index_files(root)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
            )
            validate_checkpoint_index_files(root)

    def test_hf_stage_rejects_duplicate_basenames_and_hashes_tooling(self):
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import argparse
        import hf_stage  # noqa: E402
        with tempfile.TemporaryDirectory() as d:
            d1, d2 = Path(d) / "d1", Path(d) / "d2"
            d1.mkdir()
            d2.mkdir()
            rec = json.dumps({
                "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                "metadata": {"source_id": "rust-lang/rust:tests/ui", "license": "MIT-OR-Apache-2.0"},
            }) + "\n"
            f1, f2 = d1 / "train.jsonl", d2 / "train.jsonl"
            f1.write_text(rec, encoding="utf-8")
            f2.write_text(rec, encoding="utf-8")
            orig = hf_stage.load_secret_detector
            hf_stage.load_secret_detector = lambda _: (lambda _: [])
            try:
                dup_args = argparse.Namespace(stream="A", inputs=[str(f1), str(f2)], val=None, repo="x/y",
                                              policy=None, secret_scanner=None, no_tooling=False, dry_run=True)
                res = hf_stage.stage(dup_args)
                self.assertFalse(res["ok"])
                self.assertTrue(any("duplicate input basename" in e for e in res["errors"]))
                ok_args = argparse.Namespace(stream="A", inputs=[str(f1)], val=None, repo="x/y",
                                             policy=None, secret_scanner=None, no_tooling=False, dry_run=True)
                res_ok = hf_stage.stage(ok_args)
                self.assertTrue(res_ok["ok"], res_ok.get("errors"))
                self.assertIn("tooling/requirements-colab.txt", res_ok["manifest"]["files"])
                bad_repo = argparse.Namespace(stream="A", inputs=[str(f1)], val=None, repo="../evil",
                                              policy=None, secret_scanner=None, no_tooling=False, dry_run=True)
                with self.assertRaises(SystemExit):
                    hf_stage.stage(bad_repo)
            finally:
                hf_stage.load_secret_detector = orig


class ToolingTests(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([sys.executable, *args], cwd=REPO_ROOT, capture_output=True, text=True)

    def test_notebooks_up_to_date(self):
        r = self._run("scripts/build_notebooks.py", "--check")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_notebooks_are_valid_json_and_drive_free(self):
        for nb in (REPO_ROOT / "notebooks").glob("*.ipynb"):
            data = json.loads(nb.read_text(encoding="utf-8"))
            src = "".join("".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code")
            self.assertNotIn("drive.mount", src, nb.name)

    def test_notebook_code_cells_compile(self):
        import re
        for nb in (REPO_ROOT / "notebooks").glob("*.ipynb"):
            data = json.loads(nb.read_text(encoding="utf-8"))
            for i, cell in enumerate(c for c in data["cells"] if c["cell_type"] == "code"):
                # IPython shell escapes (`!cmd`, possibly indented) -> `pass` for a pure-Python syntax check
                py = re.sub(r"^(\s*)!.*$", r"\1pass", "".join(cell["source"]), flags=re.MULTILINE)
                compile(py, f"{nb.name}[{i}]", "exec")

    def test_agy_skill_and_tooling_bundle(self):
        for rel in ("AGENTS.md", "README.md", ".agents/skills/guap-code-colab/SKILL.md"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
            for needle in ("c:\\users\\", "c:/users/", "/home/", "antiworkspace"):
                self.assertNotIn(needle, text, f"personal host path in shipped file {rel}")
        skill = (REPO_ROOT / ".agents" / "skills" / "guap-code-colab" / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(skill.startswith("---\nname: guap-code-colab\ndescription: "))
        self.assertIn("Never generate, rewrite, label", skill)
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import hf_stage  # noqa: E402
        for item in ("AGENTS.md", ".agents", "guap_code", "config", "licenses", "requirements-colab.txt"):
            self.assertIn(item, hf_stage.TOOLING)
            self.assertTrue((REPO_ROOT / item).exists(), item)

    def test_no_private_repo_or_host_path_leaks(self):
        forbidden_repo_token = "guap-" + "ai"
        for p in REPO_ROOT.rglob("*"):
            if not p.is_file() or any(part in {".git", "__pycache__"} for part in p.parts):
                continue
            if p.suffix not in {".py", ".md", ".json", ".txt", ".yml", ".yaml", ".ipynb"}:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore").lower()
            self.assertNotIn(forbidden_repo_token, text, f"private repo name leaked in {p.relative_to(REPO_ROOT)}")

    def test_policy_parity_self_and_upstream(self):
        r = self._run("scripts/check_policy_parity.py")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with tempfile.TemporaryDirectory() as d:
            up = Path(d) / "upstream_policy.json"
            local_pol = json.loads((REPO_ROOT / "config" / "tos-policy.json").read_text(encoding="utf-8"))
            up.write_text(json.dumps({
                "forbidden_train_path_substrs": local_pol["forbidden_train_path_substrs"][:2],
                "forbidden_provenance_regex": local_pol["forbidden_provenance_regex"],
                "guap_synthetic_source_id": local_pol["guap_synthetic_source_id"],
                "allowed_record_licenses": ["Apache-2.0", "MIT"],
                "repo_banned_patterns": local_pol["repo_banned_patterns"][:1],
            }), encoding="utf-8")
            r_ok = self._run("scripts/check_policy_parity.py", "--upstream", str(up))
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            up.write_text(json.dumps({
                "forbidden_train_path_substrs": ["missing_forbidden_path"],
                "forbidden_provenance_regex": local_pol["forbidden_provenance_regex"],
                "guap_synthetic_source_id": local_pol["guap_synthetic_source_id"],
                "allowed_record_licenses": ["MIT"],
            }), encoding="utf-8")
            r_drift = self._run("scripts/check_policy_parity.py", "--upstream", str(up))
            self.assertEqual(r_drift.returncode, 1, r_drift.stdout + r_drift.stderr)

    def test_hf_stage_dry_run_blocks_secrets_and_accepts_clean(self):
        with tempfile.TemporaryDirectory() as d:
            clean = Path(d) / "clean.jsonl"
            clean.write_text(json.dumps({
                "messages": [{"role": "user", "content": "explain E0382"}, {"role": "assistant", "content": "use after move"}],
                "metadata": {"source_id": "rust-lang/rust:tests/ui", "license": "MIT-OR-Apache-2.0"},
            }) + "\n", encoding="utf-8")
            r = self._run("scripts/hf_stage.py", "--stream", "A", "--inputs", str(clean), "--dry-run")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            dirty = Path(d) / "dirty.jsonl"
            dirty.write_text(json.dumps({
                "messages": [{"role": "user", "content": "token ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"}],
                "metadata": {"source_id": "x", "license": "MIT"},
            }) + "\n", encoding="utf-8")
            r = self._run("scripts/hf_stage.py", "--stream", "A", "--inputs", str(dirty), "--dry-run")
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
