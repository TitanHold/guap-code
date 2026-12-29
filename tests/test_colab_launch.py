import argparse
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_launch as L  # noqa: E402


def ns(**kw):
    base = dict(stream="A", model="unsloth/gemma-4-E4B-it", max_seq_length=8192, max_steps=200, run_name="pilot",
                model_repo="adpaolucci/guap-code-A-e4b", save_steps=50, epochs=None, load_in_4bit=False,
                resume=True, export_gguf=False, max_hours=2.0)
    base.update(kw)
    return argparse.Namespace(**base)


class ColabLaunchTests(unittest.TestCase):
    def test_generated_vm_code_compiles(self):
        for code in (L.setup_code("A", "adpaolucci/guap-code-data"), L.start_code(ns()), L.POLL_CODE):
            compile(code, "<vm>", "exec")

    def test_vm_setup_guards_drive_and_validates(self):
        code = L.setup_code("B", "x/y", "deadbeef")
        self.assertIn('os.path.ismount("/content/drive")', code)
        self.assertIn("--validate-only", code)
        self.assertIn('"B"', code)
        self.assertIn('"x/y"', code)
        self.assertIn('"deadbeef"', code)
        self.assertIn("unlisted files", code)
        with self.assertRaises(ValueError):
            L.setup_code("A", 'x/y"); import os; #')

    def test_validators_reject_injection_and_traversal(self):
        self.assertEqual(L.validate_run_name("pilot-e4b_1.0"), "pilot-e4b_1.0")
        for bad in ("../escape", "a/b", "run; id", "a..b", ""):
            with self.assertRaises(ValueError):
                L.validate_run_name(bad)
        self.assertEqual(L.validate_hf_repo("owner/repo-1.0"), "owner/repo-1.0")
        for bad in ("noslash", "a/b/c", "a/../b", 'a/b"'):
            with self.assertRaises(ValueError):
                L.validate_hf_repo(bad)

    def test_start_code_has_hard_timeout_and_no_inline_token(self):
        code = L.start_code(ns(max_hours=1.5))
        self.assertIn("timeout --signal=INT --kill-after=300 5400", code)
        self.assertIn("$(cat /content/.hf_token)", code)
        self.assertIn("rm -f /content/.hf_token", code)
        self.assertIn("set +e; timeout", code)
        self.assertIn('rc=$?; set -e; echo "$rc" > /content/train.rc', code)
        self.assertIn("--resume", code)
        self.assertNotIn("hf_", code.replace("/content/.hf_token", ""))
        for bad_hours in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                L.start_code(ns(max_hours=bad_hours))

    def test_drivemount_forbidden(self):
        c = L.Colab(["colab"], "s", dry_run=True)
        with self.assertRaises(RuntimeError):
            c.run("drivemount", "-s", "s")

    def test_parse_usage_best_effort(self):
        u = L.parse_usage("Compute units balance: 1,234.5\nUsage rate: 11.7 compute units/hour")
        self.assertEqual(u["balance"], 1234.5)
        self.assertEqual(u["rate_per_hour"], 11.7)
        self.assertNotIn("balance", L.parse_usage("no numbers here"))

    def test_parse_poll(self):
        out = 'noise\nGUAP_POLL {"alive": false, "rc": "0", "tail": "done"}\n'
        self.assertEqual(L.parse_poll(out)["rc"], "0")
        self.assertIsNone(L.parse_poll("garbage")["alive"])

    def test_dry_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            rc = L.main(["--stream", "A", "--run-name", "unit-dry", "--dry-run", "--colab-bin", "colab",
                         "--out-dir", d])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(d) / "unit-dry" / "calibration.json").exists())


if __name__ == "__main__":
    unittest.main()
