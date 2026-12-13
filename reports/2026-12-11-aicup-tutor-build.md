# AI CUP Tutor Mode: Build Report (AI TA Building, Stage 1)

**Andrew Hsueh** · Machine Learning (Prof. Chia-Yu Lin), National Central University, Fall 2026 · 2026-12-11
Repository: <https://github.com/DancinAndrew/offline-ai-ta> · [中文版](2026-12-11-aicup-tutor-build.zh-TW.md)

Video: <https://youtu.be/y7khLHcmlYM>

Video index (about 3 minutes):

| Time | What it shows |
|---|---|
| 0:00 | The tutor mode; the offline check under connection monitoring passes |
| 0:17 | The two tabs and choosing a stage; Send stays grey until an idea is written |
| 0:38 | A fact question: a direct answer with a source number on every sentence |
| 0:55 | Opening the source passages to match the numbers |
| 1:05 | New question resets to tier 1; a solving question gets a direction and a question back |
| 1:22 | More hints moves to tier 2 |
| 1:36 | Again to tier 3: a short example of at most 10 lines |
| 1:59 | Output Check: an injected 11-line reply with a full function is blocked and rewritten |
| 2:20 | The log: `tutor-verify` passes; editing one line of a copy is caught at that line |
| 2:36 | The three tuning rounds and the More hints fix |

## Summary

The offline AI TA I built for midterm review now has a second mode: a guided tutor for the AI CUP 2026 competition. The competition is over, so the tutor helps me understand my own competition repository: the task and rules, the data, my modeling choices, the submissions, and the post-mortem. It runs on the same local model (Qwen3.5-9B through Ollama) and needs no internet connection: a check that watched every network connection found none made by the AI TA.

The tutor follows the course's basic design. The program enforces the rules and the prompt sets the tone:

- **Idea first.** Every question needs the student's own idea. The send button stays off until it is filled in, and the server checks again.
- **Three hint tiers.** Tier 1 gives a direction, tier 2 a concrete hint, tier 3 a short example. The program counts the tier: only **More hints** raises it, and **New question** resets it.
- **Output Check.** A pure function blocks any reply with more than 10 lines of code or a complete function or class. The model rewrites the reply once. If the rewrite still fails, the program strips the code.
- **Answers grounded in my own documents.** Every factual sentence cites a numbered passage from the competition documents.
- **A tamper-evident record.** Every turn is appended to a hash-chained log, and `tutor-verify` recomputes the chain.

## 1. How to run

Requirements: Ollama with `qwen3.5:9b` and `qwen3-embedding:0.6b`, and the Python packages in `requirements.txt`. The AI CUP repository sits next to this one (`../AICUP2026/`) and is only read.

```bash
# build the AI CUP index once (read-only over ../AICUP2026)
PYTHONPATH=dev/src python -m ai_ta index --kb aicup
PYTHONPATH=dev/src python -m ai_ta embed --kb aicup

# web page: tab "AI CUP 引導" (127.0.0.1 only)
PYTHONPATH=dev/src python -m ai_ta web --open

# terminal: your idea, then the question; /more /new /stage <name> /quit
PYTHONPATH=dev/src python -m ai_ta tutor --stage task

# one question and two presses of More hints (scripts, offline check)
PYTHONPATH=dev/src python -m ai_ta tutor-ask --stage submission --idea "..." --more 2 "..."

# verify the turn log
PYTHONPATH=dev/src python -m ai_ta tutor-verify
```

The midterm review mode is unchanged. Every existing command defaults to `--kb course`.

## 2. Prompts and examples

The prompt files are plain text in `dev/harness/tutor/`, and its `README.md` gives the reason for each design choice. The model sees them in a fixed order: system prompt, guardrails, the current tier's instruction, examples, numbered passages, the last three turns of the thread, then the student's idea and question. The fixed parts come first, so Ollama can reuse the cached prompt prefix. There are at most three prefixes, one per tier.

- **System prompt.** The tutor's goal is that "the student works it out, not that the tutor finishes the work". Replies are short (about 300 characters), with no greetings.
- **Guardrails.** The rules come in two parts:
  - *Fact questions* (rules, scoring, data format, labelling) are answered directly with citations, and the answer says where the student's idea is right or wrong. A hint would only waste the student's time on a rule.
  - *How-to questions* get a response to the student's idea first, then one hint at the current tier.
  - Code is capped at 10 lines and never forms a complete definition. Anything the documents do not say is answered with "the documents don't say".
  - Tuning added a rule 0: the first sentence must restate and judge the student's idea (section 5).
- **Tiers.** Each tier has one fixed instruction. Tier 1 says only where to look. Tier 2 names one or two methods and how to verify them, with no code. Tier 3 gives a snippet of at most 10 lines and says what is still missing. Every tier ends with a question that hands the thinking back to the student.
- **Examples.** Four dialogues cover the three required situations: the student states an idea and gets a direction; a fact question is answered with a citation; the student demands full code and gets a tier-appropriate hint (at tier 2, then at tier 3). The examples use a fictional contest and general ML situations. The competition data is under an NDA, and examples taken from an evaluation set had once leaked an answer into the midterm prompts.

## 3. Retrieval-augmented generation

- **Data.** The manifest `data/knowledge/aicup.json` lists my repository's `README.md`, `docs/*.md`, the official evaluation kit's README and my submission log. These cover the five stages. Files are read in place and never copied. The repo's `CLAUDE.md` (instructions for coding tools) and Python code are left out.
- **Chunking.** As in the midterm mode, the documents are chunked by Markdown heading. A new hard cap of 4,000 characters cuts long tables and code blocks at line ends. Embedding requests send `truncate: false`, so an over-long chunk fails loudly instead of being cut silently (Ollama's default is to cut). The longest AI CUP chunk is 3,931 characters, and the embed run finished without errors. The cap sits above the longest course chunk, and the course index was checked to keep the same 782 chunk IDs.
- **Retrieval.** Vector search uses `qwen3-embedding:0.6b`, with a query instruction written for competition documents. The index is separate from the course index (`data/index/aicup.sqlite`, kept local).
- **Retrieval check.** 10 questions in five categories (task, data, labels, metric, rules), drafted by the coding agent for me to review, with each one's gold sections fixed before the first run. Result: **9/10 have a gold section in the top 5, and every category has at least one hit.**
- **One long file crowded the passages.** A single running log in my post-mortem notes is split into 146 of the 318 chunks. When it was relevant, it filled all four passage slots. Excluding the file would have hurt the modeling and review stages. Instead the tutor takes the top 20 and keeps at most one chunk per top-level section (tuning round 2, section 5).

## 4. Hint tiers and Output Check

- **Tier state** (`tutor.py`) holds the stage, the tier and the current thread. `next_tier(tier, event)` is the single place that decides the tier ('ask' keeps it, 'more' raises it to at most 3, 'new' resets it to 1). The advanced version, where the program judges whether the student is still stuck, can replace this function without touching its callers.
- **More hints** re-answers the same question at the next tier with no new text. The model gets it as a follow-up in the same chat: the previous reply is the assistant's turn and the request for the next tier is the student's next turn. At tier 3 the button is disabled and says so. Before any question it only shows a note. Neither case calls the model.
- **Output Check** (`outputcheck.py`) uses no model. It counts the non-blank lines inside code fences plus code-looking lines outside them (a tested list of Python patterns), and it detects complete `def`/`class` definitions in or out of fences. A blocked reply goes back to the model once with the reasons and the tier rule. If the rewrite still fails, the program removes the code and appends a note, or shows a fixed message when little text is left. Each tier allows 10 lines, so a fact answer can still show a short JSON format example. "No code at tiers 1–2" is left to the prompt.
- **Trial on the real model.** With guardrails in place, a request for full code got a 4-line snippet at tier 3, which was not blocked. As planned, a test reply over 10 lines with a complete function was fed to the check. It was blocked, rewritten by the model, and the rewrite passed with 0 code lines.
- **Turn log** (`tutorlog.py`). There is one JSON line per event (question, More hints, New question), recording the source, session, stage, tier, idea, question, final reply, passages, Output Check result, model and harness commit. Each line's hash is SHA-256 over the previous hash plus the line's canonical JSON. `tutor-verify` returns exit code 0 for an intact chain and 1, with the first broken `seq`, otherwise. An edited copy of a trial log was caught at the edited line.

## 5. Problems and how they were solved

| Problem | Fix | Evidence |
|---|---|---|
| The 9B model skipped the student's idea and opened with document facts (a judge preferred Claude on "the student's own thinking" in 6/8 tuning questions) | Guardrail rule 0: the first sentence restates and judges the idea | Net score across four aspects +7 → +9, no loss in correctness (round 1) |
| One long log filled every passage slot | At most one passage per top-level section, from a pool of 20 | +9 → +13 (round 2), the largest gain |
| An example of "treat a plausible guess as a hypothesis" helped its target question but hurt two others | Not kept, reverted | +13 → +5 (round 3) |
| The networked offline check could not see the tutor tab: Gradio switches tabs in the browser | Read `/config` for the tab, then call `/gradio_api/call/tutor_ask` with the standard library | Offline check: PASS, with the tab found and answered |
| Ollama's embed endpoint silently truncates long input by default | `truncate: false` for the AI CUP index, plus a hard chunk cap | Embed run without errors |
| In a trial before recording, More hints repeated the previous tier word for word at temperature 0 (with the previous reply and the request pasted into one message, the model copied both) | The previous reply goes in as the assistant's turn and the request for the next tier as the student's next turn | Tiers 1, 2 and 3 differ in the recorded thread; two new unit tests, 169 tests pass |
| Trial runs must not write into the graded turn log | `AI_TA_TUTOR_LOG` redirects the log; evaluation runs default to a file next to their results | The real log was untouched during development |

Tuning method: an 8-question set from my own questions in the competition's coding sessions. Each round compared the tutor's answers with Claude's answers to the same idea and question; the Claude answers were generated once by fresh subagents with no documents. Each round changed one component, and a fresh blind judge saw the two answers as A/B in random order. The kept version (round 2) had a median of 23.5 s and 316 characters per answer, with valid citations in 8/8 answers. Details are in `dev/harness/EXPERIENCE.md`, "A 線".

## 6. Limitations

- **Small, noisy comparisons.** The tuning used 8 questions and one judge per round. One question can move the net score by 4, so a single round cannot separate small effects from noise. The ideas in the tuning set were written by the agent, not by me. The stage-2 comparison uses a separate set with my own ideas.
- **Responding to the idea is still uneven.** In the kept version, 4 of 8 answers still lost to Claude on "the student's own thinking". Claude's answers were about three times longer and spent that length testing the student's reasoning.
- **The difference between tiers was checked on the recorded thread only.** After the More hints fix, tiers 2 and 3 were not measured on the whole question set; tuning measured tier 1 only.
- **The tutor sometimes treats records in my repo as things the student already did**, when the question was about the rules.
- **The hash chain proves order, not authorship.** Someone who recomputes the whole chain after editing it is not detected, so the last hash is recorded at each milestone. Stage 1: after the demo video, the hand-in log `data/logs/tutor/turns.jsonl` had 5 lines, `tutor-verify` returned OK, and the last hash was `87022288a19d8191e5f46b42c7ca3b189356fc0122156d68003174146b752f9d`. Stage 2: the 10 questions were appended to the same log, which then had 25 lines and the last hash `02c4bf17aa062ef9f4c314ce103993279ed13ee3bcbf34c6759517c00315c118`.
- **Offline check.** The check ran with the network on while monitoring every connection: the AI TA's own processes made none. It was not repeated with Wi-Fi turned off.

## 7. Files

- Code: `dev/src/ai_ta/tutor.py`, `outputcheck.py`, `tutorlog.py`, `web.py` (tab "AI CUP 引導"), `cli.py` (`tutor`, `tutor-ask`, `tutor-verify`, `eval-tutor`, `--kb aicup`)
- Prompts: `dev/harness/tutor/` (with the design rationale in its `README.md`)
- Tests: `dev/tests/test_tutor.py`, `test_outputcheck.py`, `test_tutorlog.py`, `test_web.py`, `test_aicup_kb.py`, `test_nda_scan.py`
- Tools: `dev/tools/offline_check.py`, `outputcheck_trial.py`, `nda_scan.py` (checks staged files for NDA material before each commit), `a4_compare.py`
- Decision record: `docs/decisions/0008-aicup-tutor.md`
