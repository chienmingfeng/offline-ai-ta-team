"""A1 (decision 0008 §2): knowledge-base settings, the hard cap on chunk length, and embed's truncate flag."""

import unittest
from unittest import mock

from ai_ta import config, index, ingest, llm


class ForceSplitTest(unittest.TestCase):
    def test_short_section_untouched(self):
        text = "# T\n\n" + "短句。\n" * 50
        self.assertEqual(ingest._parts(text, 0, len(text)), [(0, len(text))])

    def test_long_code_block_is_cut_under_the_cap(self):
        body = "```\n" + "".join(f"x_{i} = {i}  # 一行程式\n" for i in range(600)) + "```\n"
        text = "# T\n\n## 程式\n\n" + body
        chunks = ingest.heading_chunks("a.md", text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.text) <= ingest.HARD_MAX_CHARS for c in chunks))
        self.assertEqual("".join(c.text for c in chunks), text[text.index("## 程式"):])   # nothing lost

    def test_one_very_long_line(self):
        text = "# T\n\n" + "字" * (ingest.HARD_MAX_CHARS * 2 + 10) + "\n"
        spans = ingest._parts(text, 0, len(text))
        self.assertTrue(all(b - a <= ingest.HARD_MAX_CHARS for a, b in spans))
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(text))


class EmbedTruncateTest(unittest.TestCase):
    def payloads(self, **kwargs):
        with mock.patch.object(llm, "_post", return_value={"embeddings": [[0.0]]}) as post:
            llm.embed(["a"], "m", **kwargs)
        return post.call_args.args[1]

    def test_default_sends_no_truncate_field(self):
        self.assertNotIn("truncate", self.payloads())

    def test_false_is_sent(self):
        self.assertIs(self.payloads(truncate=False)["truncate"], False)


class KnowledgeBaseTest(unittest.TestCase):
    def test_course_paths_unchanged(self):
        self.assertEqual(config.manifest_path("course"), config.KNOWLEDGE_MANIFEST)
        self.assertEqual(config.index_path("course"), config.INDEX_DB)
        self.assertEqual(config.runs_dir("course"), config.EVAL_DIR / "runs")

    def test_aicup_paths_are_separate_and_private(self):
        self.assertEqual(config.index_path("aicup").name, "aicup.sqlite")
        self.assertEqual(config.manifest_path("aicup").name, "aicup.json")
        self.assertIn("private", config.runs_dir("aicup").parts)

    def test_query_templates(self):
        model = "qwen3-embedding:0.6b"
        self.assertEqual(index.query_text(model, "q"), index.QUERY_TEMPLATES[model].format(query="q"))
        self.assertIn("AI CUP", index.query_text(model, "q", "aicup"))
        self.assertNotIn("course notes", index.query_text(model, "q", "aicup"))

    def test_aicup_manifest_reads(self):
        manifest = ingest.load_manifest(config.manifest_path("aicup"))
        self.assertTrue(all(p.startswith("AICUP2026/") for p in manifest.include))
        self.assertFalse(any("CLAUDE.md" in p for p in manifest.include))


if __name__ == "__main__":
    unittest.main()
