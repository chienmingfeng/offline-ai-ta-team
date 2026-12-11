"""nda_scan: each kind of match, and the exemptions. Fixtures are built at run time, so this file holds no
string the scan itself would flag."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("nda_scan", Path(__file__).resolve().parents[1] / "tools" / "nda_scan.py")
nda_scan = importlib.util.module_from_spec(SPEC)
sys.modules["nda_scan"] = nda_scan   # dataclasses look the module up while the file runs
SPEC.loader.exec_module(nda_scan)

KIT = "這是一段虛構的評分說明文字，用來測試掃描能不能找到三十個字元以上的相同內容。第二句也是編的。\n|---|---|---|---|---|---|---|---|\n"
LOG = "第 1 次：分數 0." + "1234" + "5，另一個數 3.14。\n"


class NdaScanTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "log.md").write_text(LOG, encoding="utf-8")
        (tmp / "kit.md").write_text(KIT, encoding="utf-8")
        self.rules = nda_scan.load_rules(tmp / "log.md", tmp / "kit.md")

    def kinds(self, text):
        return [m.kind for m in nda_scan.scan_text("f.md", text, self.rules)]

    def test_clean_text(self):
        self.assertEqual(self.kinds("檢索命中 9/10，回答時間中位數 12.5 秒。\n"), [])

    def test_hex32(self):
        self.assertEqual(self.kinds("checksum " + "a1" * 16 + "\n"), ["hex32"])
        self.assertEqual(self.kinds("commit " + "a1" * 20 + "\n"), [])   # 40 characters is a git hash, not md5

    def test_image_name(self):
        self.assertEqual(self.kinds("see frame_" + "07.jp" + "g\n"), ["image"])

    def test_repo_own_image_is_exempt(self):
        own = "shot." + "png"
        rules = nda_scan.Rules(self.rules.scores, self.rules.kit_windows, frozenset({own}))
        self.assertEqual(nda_scan.scan_text("f.md", f"![x](docs/{own})\n", rules), [])

    def test_score_from_log_only(self):
        self.assertEqual(self.kinds("public 0." + "12345\n"), ["score"])
        self.assertEqual(self.kinds("other 0.98765\n"), [])
        self.assertEqual(self.kinds("pi 3.14\n"), [])          # fewer than 4 decimals

    def test_kit_text(self):
        copied = KIT[3:40]
        found = nda_scan.scan_text("f.md", "前言\n" + copied + "\n", self.rules)
        self.assertEqual([(m.kind, m.line) for m in found], [("kit-text", 2)])

    def test_table_rule_is_not_text(self):
        self.assertEqual(self.kinds("|---|---|---|---|---|---|---|---|\n"), [])


if __name__ == "__main__":
    unittest.main()
