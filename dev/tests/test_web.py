"""Tests for the web page's offline settings and links, without starting a server. Run from the repo root:

    PYTHONPATH=dev/src ../.venv/bin/python -m unittest discover -s dev/tests
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

from ai_ta import config, llm, tutor, web
from ai_ta.ingest import Chunk, PageLink
from ai_ta.retrieve import Hit
from ai_ta.tutorlog import TutorLog


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = dict(enumerate(chunks))


def chunk(*links: PageLink) -> Chunk:
    return Chunk("a", "heading", "note.md", ("Note", "a"), 2, 1, 0, 10, "text", links)


class WebTest(unittest.TestCase):
    def test_analytics_and_the_version_check_are_off(self):
        self.assertEqual(os.environ.get("GRADIO_ANALYTICS_ENABLED"), "False")

    def test_message_text_unwraps_gradio_message_parts(self):
        # What Gradio 6's Chatbot hands back for a typed 「放棄」.
        self.assertEqual(web.message_text([{"text": "放棄", "type": "text"}]), "放棄")
        self.assertEqual(web.message_text("放棄"), "放棄")
        self.assertEqual(web.message_text({"text": "提示", "type": "text"}), "提示")
        self.assertEqual(web.message_text([{"text": "a", "type": "text"}, {"path": "x." + "png", "type": "file"},
                                           {"text": "b", "type": "text"}]), "ab")

    def test_a_slide_link_opens_the_pdf_page(self):
        url = web.page_url(PageLink("Week5、6/課程PPT/1. Classification.pdf", 21, "分類講義 p.21"))
        self.assertTrue(url.startswith("/gradio_api/file="))
        self.assertTrue(url.endswith("#page=21"))
        self.assertEqual(unquote(url[len("/gradio_api/file="):-len("#page=21")]),
                         str(config.VAULT_ROOT / "Week5、6/課程PPT/1. Classification.pdf"))

    def test_only_the_slide_folders_are_served(self):
        retriever = FakeRetriever([chunk(PageLink("Week1/a.pdf", 1, "p.1"), PageLink("Week1/b.pdf", 2, "p.2")),
                                   chunk(PageLink("Week5、6/課程PPT/c.pdf", 3, "p.3"))])
        self.assertEqual(web.slide_folders(retriever),
                         sorted([str(config.VAULT_ROOT / "Week1"), str(config.VAULT_ROOT / "Week5、6/課程PPT")]))

    def test_the_page_builds_without_starting_a_server(self):
        demo = web.build(FakeRetriever([chunk()]))
        self.assertEqual(demo.title, "AI TA 複習")


class FakeTutorRetriever(FakeRetriever):
    def search(self, query, k=5):
        return [Hit(Chunk(f"d#{i}", "heading", "AICUP2026/doc.md", ("Doc", str(i)), 2, 1, 0, 10,
                          "段落內容 ![圖](http://example.com/x)", ()), 1.0) for i in range(1, k + 1)]


def fake_chat(messages, **kwargs):
    return llm.ChatResult("先看評分方式 [1]。你覺得呢？", "", 0.01, 1, 1)


def config_text(demo) -> str:
    return json.dumps(demo.get_config_file(), ensure_ascii=False)


class TutorTabTest(unittest.TestCase):
    def setUp(self):
        self.log_path = Path(tempfile.mkdtemp()) / "turns.jsonl"
        self.demo = web.build(FakeRetriever([chunk()]), tutor_retriever=FakeTutorRetriever([chunk()]),
                              tutor_log=TutorLog(self.log_path), tutor_chat=fake_chat)
        self.request = SimpleNamespace(session_hash="test-session")

    def fn(self, api_name):
        return next(f.fn for f in self.demo.fns.values() if f.api_name == api_name)

    def test_title_and_both_tabs(self):
        self.assertEqual(self.demo.title, "AI TA 複習")
        text = config_text(self.demo)
        self.assertIn('"複習"', text)
        self.assertIn(web.TUTOR_TAB, text)

    def test_api_names_for_the_offline_check(self):
        names = {f.api_name for f in self.demo.fns.values()}
        self.assertTrue({"tutor_ask", "tutor_more", "tutor_new"} <= names)

    def test_without_an_aicup_index_the_tab_says_how_to_build_it(self):
        demo = web.build(FakeRetriever([chunk()]))
        self.assertIn("index --kb aicup", config_text(demo))
        self.assertEqual(demo.title, "AI TA 複習")

    def test_idea_is_required(self):
        history, *_ = self.fn("tutor_ask")("task", "  ", "怎麼做？", [], self.request)
        self.assertEqual(history[-1]["content"], tutor.IDEA_REQUIRED)
        self.assertFalse(self.log_path.exists())

    def test_ask_more_new(self):
        history, idea, question, tier, sources, _ = self.fn("tutor_ask")("modeling", "我覺得是 F1", "分數怎麼算？", [],
                                                                         self.request)
        self.assertIn("（第 1 層）", history[-1]["content"])
        self.assertEqual((idea, question), ("", ""))
        self.assertIn("```text", sources)           # passage text shown in a code block
        self.assertIn("AICUP2026/doc.md", sources)
        history, tier, _, _ = self.fn("tutor_more")(history, self.request)
        self.assertIn("第 2 層", tier)
        history, tier, _, _ = self.fn("tutor_new")(self.request)
        self.assertIn("第 1 層", tier)
        rows = [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["event"], r["source"], r["stage"]) for r in rows],
                         [("ask", "web", "modeling"), ("more", "web", "modeling"), ("new", "web", "modeling")])

    def test_aicup_folder_is_not_served(self):
        self.assertFalse(any("AICUP2026" in folder for folder in web.slide_folders(FakeTutorRetriever([chunk()]))))


if __name__ == "__main__":
    unittest.main()
