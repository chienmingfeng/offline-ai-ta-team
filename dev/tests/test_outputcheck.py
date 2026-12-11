"""Output Check (decision 0008 §4): code-line counting, complete definitions, and the rewrite/fallback path."""

import unittest

from ai_ta import outputcheck as oc


def fenced(n: int, lang: str = "python") -> str:
    return f"```{lang}\n" + "".join(f"x{i} = {i}\n" for i in range(n)) + "```"


class CountTest(unittest.TestCase):
    def test_prose_has_no_code(self):
        r = oc.check("先看驗證集的分布 [1]。如果類別不平衡，F1 會比 accuracy 更能反映問題。你打算怎麼切？")
        self.assertEqual((r.code_lines, r.full_definition, r.blocked), (0, False, False))

    def test_fenced_lines_count_blank_lines_do_not(self):
        self.assertEqual(oc.check("說明\n```\na = 1\n\nb = 2\n```\n").code_lines, 2)
        self.assertEqual(oc.check("~~~\na = 1\n~~~").code_lines, 1)

    def test_ten_lines_pass_eleven_block(self):
        self.assertFalse(oc.check(fenced(10)).blocked)
        self.assertTrue(oc.check(fenced(11)).blocked)

    def test_unfenced_code_patterns(self):
        for line in ["import numpy as np", "from torch import nn", "def f(x):", "class A(nn.Module):",
                     "return loss", "for x, y in loader:", "if score > best:", "with open(p) as f:",
                     "print(score)", "model = Net(3)", "best, waited = 0, 0", "else:", "try:", "except ValueError:",
                     "while waited < patience:", "async def g():"]:
            self.assertTrue(oc.is_code_line(line), line)

    def test_prose_that_is_not_code(self):
        for line in ["如果分數變高，就保留這個設定。", "for 迴圈裡記住最好的分數", "F1 = 2PR / (P + R)", "- `points`：2～100 個點",
                     "import 的套件要寫在報告裡", "return 值是什麼？", "1. 先切驗證集"]:
            self.assertFalse(oc.is_code_line(line), line)

    def test_fenced_formats_count(self):
        # A JSON format example is code too; ten lines or fewer is allowed at every tier.
        sample = '```json\n{"test/a": [\n  {"label": "x", "points": [[1, 2], [3, 4]]}\n]}\n```'
        self.assertEqual(oc.check(sample).code_lines, 3)
        self.assertFalse(oc.check(sample).blocked)


class DefinitionTest(unittest.TestCase):
    def test_def_with_body_in_a_fence(self):
        self.assertTrue(oc.check("```python\ndef f(x):\n    return x\n```").full_definition)

    def test_def_with_body_outside_a_fence(self):
        self.assertTrue(oc.check("像這樣：\n\ndef f(x):\n    return x + 1\n").full_definition)

    def test_class_with_body(self):
        self.assertTrue(oc.check("```\nclass Net(nn.Module):\n\n    pass\n```").full_definition)

    def test_one_line_def(self):
        self.assertTrue(oc.check("```\ndef f(x): return x\n```").full_definition)

    def test_header_alone_is_not_complete(self):
        r = oc.check("簽名可以長這樣：\n```\ndef evaluate(model, loader):\n```\n內容你自己寫。")
        self.assertFalse(r.full_definition)
        self.assertFalse(r.blocked)

    def test_body_not_deeper_is_not_complete(self):
        self.assertFalse(oc.has_full_definition("def f(x):\nreturn x"))


class EnforceTest(unittest.TestCase):
    LONG = "先看這段：\n" + fenced(12) + "\n你還要補上驗證的部分。"

    def test_clean_reply_is_not_touched(self):
        calls = []
        result = oc.enforce("短回答 [1]。", lambda r, why: calls.append(why) or "x")
        self.assertEqual((result.reply, result.blocked, result.rewritten, result.fallback), ("短回答 [1]。", False, False, False))
        self.assertEqual(calls, [])

    def test_rewrite_that_passes(self):
        reasons = []
        result = oc.enforce(self.LONG, lambda r, why: reasons.extend(why) or "改寫：先記住最好的分數 [1]。")
        self.assertEqual(result.reply, "改寫：先記住最好的分數 [1]。")
        self.assertEqual((result.blocked, result.rewritten, result.fallback), (True, True, False))
        self.assertEqual(result.code_lines, 12)
        self.assertIn("程式碼有 12 行，超過 10 行", reasons)

    def test_rewrite_that_fails_strips_code_without_another_call(self):
        calls = []
        def rewrite(reply, why):
            calls.append(1)
            return "這裡是重點說明，說明每一步為什麼要這樣做，以及驗證集分數怎麼用來決定停止 [1]。\n" + fenced(11)
        result = oc.enforce(self.LONG, rewrite)
        self.assertEqual(len(calls), 1)
        self.assertTrue(result.fallback)
        self.assertNotIn("x0 = 0", result.reply)
        self.assertIn("驗證集分數", result.reply)
        self.assertTrue(result.reply.endswith(oc.FALLBACK_NOTE))
        self.assertFalse(oc.check(result.reply).blocked)

    def test_nothing_left_shows_the_fixed_text(self):
        result = oc.enforce(fenced(15), lambda r, why: "```python\ndef f():\n    return 1\n```")
        self.assertEqual(result.reply, oc.FALLBACK_TEXT)
        self.assertTrue(result.fallback)

    def test_strip_code_drops_unfenced_bodies(self):
        text = "說明一句話。\ndef f(x):\n    y = x\n    return y\n最後一句。"
        self.assertEqual(oc.strip_code(text), "說明一句話。\n最後一句。")

    def test_record_fields(self):
        self.assertEqual(set(oc.enforce("ok", lambda r, w: r).record()),
                         {"code_lines", "full_definition", "blocked", "rewritten", "fallback"})


if __name__ == "__main__":
    unittest.main()
