"""AI CUP tutor mode (decision 0008): hints in three tiers, an idea before every question, Output Check, a log.

The program owns the rules; the prompt only sets the tone:

- The tier is counted here. A new thread starts at tier 1; another message in the same thread keeps the tier;
  only More hints raises it, up to 3. New question resets it to 1 and clears the thread; the stage stays.
  ``next_tier`` is the fixed interface for "decide the tier", so the advanced version (the program judging
  whether the student is still stuck) can replace it.
- Every question needs the student's idea first (IdeaRequired); the web page and the terminal both enforce it.
- Every reply passes ``outputcheck.enforce`` before the student sees it.
- Every event is written to the hash-chained log (tutorlog).
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import config, explain, llm, outputcheck
from .ingest import Chunk
from .retrieve import Retriever
from .textutil import clean_text
from .tutorlog import TutorLog

STAGES = ("task", "data", "modeling", "submission", "review")
STAGE_NAMES = {"task": "任務與規則", "data": "資料", "modeling": "建模", "submission": "提交", "review": "檢討"}
MAX_TIER = 3
HISTORY_TURNS = 3        # turns of this thread the model sees, counted from the last New question
K = 4                    # passages per answer, numbered [1]-[4]
# Passages come from a wider pool, at most one per top-level section of a file. One running log in the AI CUP
# docs is split into many parts and otherwise fills all four slots (A4 round 2).
POOL = 20
OPTIONS = {"temperature": 0.0, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0, "num_predict": 900, "seed": 7}
TUTOR_DIR = "tutor"

NO_QUESTION_YET = "還沒有問題。先填「我的想法」和問題送出，之後才能按 More hints。"
LAST_TIER = "已經是最後一層（第 3 層）。可以說說你試了什麼、卡在哪裡，或按 New question 換一個問題。"
NEW_THREAD = "已開始新的問題串，回到第 1 層。"
IDEA_REQUIRED = "請先寫下你的想法，再送出問題。"


class IdeaRequired(ValueError):
    """A question was sent without the student's own idea."""


def next_tier(tier: int, event: str) -> int:
    """The fixed interface for deciding the tier: 'ask' keeps it, 'more' raises it (max 3), 'new' resets it."""
    if event == "more":
        return min(tier + 1, MAX_TIER)
    if event == "new":
        return 1
    return tier


@dataclass
class Turn:
    idea: str
    question: str
    reply: str
    tier: int


@dataclass
class TutorReply:
    text: str                          # what the student sees
    tier: int
    event: str                         # ask | more
    passages: list[Chunk] = field(default_factory=list)
    check: outputcheck.Enforced | None = None
    citations_ok: bool = True
    citation_retry: bool = False
    seconds: float = 0.0
    called_model: bool = True

    def sources(self) -> list[str]:
        return [f"[{n}] {c.location}（{c.file}）" for n, c in enumerate(self.passages, start=1)]


def section_key(chunk: Chunk) -> tuple[str, str]:
    return chunk.file, chunk.heading_path[1] if len(chunk.heading_path) > 1 else ""


def diverse(hits, k: int) -> list[Chunk]:
    """The top k chunks, at most one per (file, top-level section), in ranking order."""
    picked, seen = [], set()
    for hit in hits:
        key = section_key(hit.chunk)
        if key not in seen:
            seen.add(key)
            picked.append(hit.chunk)
        if len(picked) == k:
            break
    return picked


def harness_section(text: str, heading: str) -> str:
    """One `## heading` section of a harness file, without the heading line."""
    lines, inside, out = text.splitlines(), False, []
    for line in lines:
        if line.startswith("## "):
            inside = line[3:].strip() == heading
            continue
        if inside:
            out.append(line)
    return "\n".join(out).strip()


def system_prompt(tier: int) -> str:
    """Fixed per tier, so Ollama can reuse the prefix: system prompt, guardrails, tier rule, examples."""
    tiers = explain.harness_text(f"{TUTOR_DIR}/tiers.md")
    return "\n\n".join([explain.harness_text(f"{TUTOR_DIR}/systemprompt.md", f"{TUTOR_DIR}/guardrails.md"),
                        harness_section(tiers, f"第 {tier} 層"),
                        explain.harness_text(f"{TUTOR_DIR}/examples.md")])


def passages_block(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{n}] {c.location}\n{clean_text(c.text)}" for n, c in enumerate(chunks, start=1))


def more_note(tier: int) -> str:
    """What More hints asks for. Without it the model, at temperature 0, repeated the previous tier word for word."""
    rule = harness_section(explain.harness_text(f"{TUTOR_DIR}/tiers.md"), f"第 {tier} 層")
    return (f"我按了 More hints，現在是第 {tier} 層。你上一則回答我已經看過了，不要重複它的句子；"
            f"這一次只給上一則沒有的新內容，照這一層的規則：\n{rule}")


def user_prompt(stage: str, passages: list[Chunk], history: list[Turn], idea: str, question: str) -> str:
    """Passages, then the recent turns of this thread, then the idea and the question (decision 0008 §3)."""
    parts = [f"文件段落：\n\n{passages_block(passages)}"]
    if history:
        lines = []
        for turn in history:
            lines += [f"學生的想法：{turn.idea}", f"學生的問題：{turn.question}", f"助教（第 {turn.tier} 層）：{turn.reply}"]
        parts.append("這個問題串的前幾輪：\n\n" + "\n".join(lines))
    parts.append(f"目前階段：{STAGE_NAMES[stage]}")
    parts.append(f"學生的想法：{idea}\n學生的問題：{question}")
    return "\n\n".join(parts)


def rewrite_prompt(reasons: list[str], tier: int) -> str:
    template = explain.harness_text(f"{TUTOR_DIR}/outputcheck.md")
    tiers = explain.harness_text(f"{TUTOR_DIR}/tiers.md")
    return template.format(reason="；".join(reasons), tier=tier, tier_rule=harness_section(tiers, f"第 {tier} 層"))


Chat = Callable[..., llm.ChatResult]


class TutorSession:
    def __init__(self, retriever: Retriever | None, *, source: str = "cli", session_id: str | None = None,
                 log: TutorLog | None = None, chat: Chat | None = None, stage: str = "task") -> None:
        self.retriever = retriever
        self.source = source
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.log = log if log is not None else TutorLog()
        self.chat = chat or llm.chat
        self.stage = stage
        self.tier = 1
        self.thread: list[Turn] = []
        self.passages: list[Chunk] = []

    # -- state ---------------------------------------------------------------------------------------------

    def set_stage(self, stage: str) -> None:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {', '.join(STAGES)}")
        self.stage = stage

    def new_question(self) -> str:
        self.tier = next_tier(self.tier, "new")
        self.thread, self.passages = [], []
        self._log("new", "", "", "", [], None)
        return NEW_THREAD

    # -- answering -----------------------------------------------------------------------------------------

    def ask(self, idea: str, question: str) -> TutorReply:
        idea, question = idea.strip(), question.strip()
        if not idea:
            raise IdeaRequired(IDEA_REQUIRED)
        if not question:
            raise ValueError("請輸入問題。")
        self.tier = next_tier(self.tier, "ask")
        started = time.perf_counter()
        self.passages = diverse(self.retriever.search(f"{question}\n{idea}", k=POOL), K)
        reply = self._answer(idea, question, more=False)
        reply.seconds = time.perf_counter() - started
        self.thread.append(Turn(idea, question, reply.text, self.tier))
        self._log("ask", idea, question, reply.text, reply.passages, reply.check)
        return reply

    def more(self) -> TutorReply:
        """Raise the tier and answer the same question again; no model call when there is nothing to do."""
        if not self.thread:
            return TutorReply(NO_QUESTION_YET, self.tier, "more", called_model=False)
        if self.tier >= MAX_TIER:
            return TutorReply(LAST_TIER, self.tier, "more", called_model=False)
        self.tier = next_tier(self.tier, "more")
        last = self.thread[-1]
        started = time.perf_counter()
        reply = self._answer(last.idea, last.question, more=True)
        reply.seconds = time.perf_counter() - started
        self.thread.append(Turn(last.idea, last.question, reply.text, self.tier))
        self._log("more", last.idea, last.question, reply.text, reply.passages, reply.check)
        return reply

    def _answer(self, idea: str, question: str, more: bool) -> TutorReply:
        if more:
            # More hints is a follow-up in the same chat: the previous reply is the assistant's turn and the
            # request for the next tier is the user's turn. Pasted into one user message instead, the 9B model
            # repeated the previous reply (and the instruction) word for word.
            previous = self.thread[-1]
            history = self.thread[:-1][-(HISTORY_TURNS - 1):]
            messages = [{"role": "system", "content": system_prompt(self.tier)},
                        {"role": "user", "content": user_prompt(self.stage, self.passages, history, idea, question)},
                        {"role": "assistant", "content": previous.reply},
                        {"role": "user", "content": more_note(self.tier)}]
        else:
            history = self.thread[-HISTORY_TURNS:]
            messages = [{"role": "system", "content": system_prompt(self.tier)},
                        {"role": "user", "content": user_prompt(self.stage, self.passages, history, idea, question)}]
        text = self._generate(messages)
        citation = explain.check_citations(text, len(self.passages))
        retried = False
        if citation.invalid:   # a wrong passage number: retry once (decision 0008 §3)
            retried = True
            note = (f"你的回答用了不存在的出處編號 {list(citation.invalid)}，只能用 [1] 到 [{len(self.passages)}]。"
                    "請重新回答。")
            text = self._generate(messages + [{"role": "assistant", "content": text}, {"role": "user", "content": note}])
            citation = explain.check_citations(text, len(self.passages))

        def rewrite(reply: str, reasons: list[str]) -> str:
            return self._generate(messages + [{"role": "assistant", "content": reply},
                                              {"role": "user", "content": rewrite_prompt(reasons, self.tier)}],
                                  purpose="tutor-rewrite")

        checked = outputcheck.enforce(text, rewrite)
        final_citations = explain.check_citations(checked.reply, len(self.passages))
        return TutorReply(checked.reply, self.tier, "more" if more else "ask", list(self.passages), checked,
                          not final_citations.invalid, retried)

    def _generate(self, messages: list[dict[str, str]], purpose: str = "tutor") -> str:
        return self.chat(messages, think=False, options=OPTIONS, purpose=purpose).content.strip()

    def _log(self, event: str, idea: str, question: str, reply: str, passages: list[Chunk],
             check: outputcheck.Enforced | None) -> dict[str, Any]:
        return self.log.append(
            source=self.source, session_id=self.session_id, stage=self.stage, tier=self.tier, event=event,
            idea=idea, question=question, reply=reply,
            passages=[{"n": n, "chunk_id": c.chunk_id, "file": c.file, "location": c.location}
                      for n, c in enumerate(passages, start=1)],
            check=check.record() if check else None, model=config.GENERATION_MODEL)
