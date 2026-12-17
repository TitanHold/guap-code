import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from guap_code import policy as P  # noqa: E402
from guap_code.collectors import clippy_ui  # noqa: E402

RS = """//@aux-build:proc_macros.rs
#![warn(clippy::needless_return)]

fn f() -> i32 {
    return 1;
    //~^ needless_return
}
"""
STDERR = """error: unneeded `return` statement
  --> tests/ui/needless_return.rs:5:5
   |
LL |     return 1;
   |     ^^^^^^^^^
   |
   = note: `-D clippy::needless-return` implied by `-D warnings`
"""
FIXED = """//@aux-build:proc_macros.rs
#![warn(clippy::needless_return)]

fn f() -> i32 {
    1
    //~^ needless_return
}
"""


class ClippyCollectorTests(unittest.TestCase):
    def test_record_shape_and_no_answer_leak(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ui = root / "tests" / "ui"
            ui.mkdir(parents=True)
            (ui / "needless_return.rs").write_text(RS, encoding="utf-8")
            (ui / "needless_return.stderr").write_text(STDERR, encoding="utf-8")
            (ui / "needless_return.fixed").write_text(FIXED, encoding="utf-8")
            rec = clippy_ui.build_record(ui / "needless_return.rs", root, "abc")
            self.assertIsNotNone(rec)
            user, answer = rec["messages"][0]["content"], rec["messages"][1]["content"]
            self.assertNotIn("//~", user)
            self.assertNotIn("//@", user)
            self.assertNotIn("needless_return.rs", answer)
            self.assertIn("src/main.rs:5:5", answer)
            code_block = user.split("```rust\n", 1)[1]
            self.assertEqual(code_block.splitlines()[4], "    return 1;")  # line 5 preserved
            self.assertIn("Corrected code", answer)
            self.assertEqual(rec["metadata"]["lints"], ["needless_return"])
            self.assertEqual(P.validate_record(rec, P.Policy.load(), "A"), [])


if __name__ == "__main__":
    unittest.main()
