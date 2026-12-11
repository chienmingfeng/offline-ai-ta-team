"""The tutor log (decision 0008 §4): append-only, hash-chained, verified by tutor-verify. Uses temp files only."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_ta import cli, tutorlog


class TutorLogTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "turns.jsonl"
        self.log = tutorlog.TutorLog(self.path)
        self.log._commit = "abc1234"

    def write(self, n=3):
        for i in range(n):
            self.log.append(source="cli", session_id="s", stage="task", tier=1, event="ask", idea=f"想法{i}",
                            question=f"問題{i}", reply="回答", passages=[], check=None, model="m")

    def lines(self):
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines()]

    def test_fields_and_chain(self):
        self.write()
        rows = self.lines()
        self.assertEqual([r["seq"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[0]["prev_hash"], tutorlog.GENESIS)
        self.assertEqual(rows[1]["prev_hash"], rows[0]["hash"])
        self.assertEqual(set(rows[0]), set(tutorlog.FIELDS))
        self.assertTrue(rows[0]["time"].endswith("+08:00"))
        self.assertEqual(rows[0]["harness_commit"], "abc1234")
        self.assertIn("想法0", self.path.read_text(encoding="utf-8"))   # stored as UTF-8, not \\u escapes

    def test_hash_definition(self):
        self.write(1)
        row = self.lines()[0]
        body = {k: v for k, v in row.items() if k != "hash"}
        import hashlib
        expected = hashlib.sha256((row["prev_hash"] + json.dumps(body, sort_keys=True, ensure_ascii=False,
                                                                  separators=(",", ":"))).encode()).hexdigest()
        self.assertEqual(row["hash"], expected)

    def test_verify_ok(self):
        self.write()
        result = tutorlog.verify(self.path)
        self.assertTrue(result.ok)
        self.assertEqual(result.lines, 3)

    def test_edited_line_is_caught(self):
        self.write()
        rows = self.path.read_text(encoding="utf-8").splitlines()
        rows[1] = rows[1].replace("想法1", "改過的想法")
        self.path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        result = tutorlog.verify(self.path)
        self.assertFalse(result.ok)
        self.assertEqual(result.first_bad_seq, 2)

    def test_deleted_line_is_caught(self):
        self.write()
        rows = self.path.read_text(encoding="utf-8").splitlines()
        self.path.write_text("\n".join([rows[0], rows[2]]) + "\n", encoding="utf-8")
        self.assertEqual(tutorlog.verify(self.path).first_bad_seq, 2)

    def test_appending_continues_the_chain_after_reopening(self):
        self.write(2)
        again = tutorlog.TutorLog(self.path)
        again._commit = "abc1234"
        again.append(source="web", session_id="t", stage="data", tier=2, event="more", idea="", question="",
                     reply="", passages=[], check=None, model="m")
        self.assertTrue(tutorlog.verify(self.path).ok)
        self.assertEqual(self.lines()[-1]["seq"], 3)

    def test_env_var_sets_the_path(self):
        with mock.patch.dict(os.environ, {"AI_TA_TUTOR_LOG": str(self.path)}):
            self.assertEqual(tutorlog.TutorLog().path, self.path)

    def test_no_edit_or_delete_api(self):
        public = {name for name in dir(tutorlog.TutorLog) if not name.startswith("_")}
        self.assertEqual(public, {"append", "harness_commit"})

    def test_cli_exit_codes(self):
        self.write()
        with mock.patch.object(cli.console, "print"):
            self.assertEqual(cli.main(["tutor-verify", "--log", str(self.path)]), 0)
            self.path.write_text(self.path.read_text(encoding="utf-8").replace("問題2", "問題X"), encoding="utf-8")
            self.assertEqual(cli.main(["tutor-verify", "--log", str(self.path)]), 1)


if __name__ == "__main__":
    unittest.main()
