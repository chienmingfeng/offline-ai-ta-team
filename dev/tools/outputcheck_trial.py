"""Output Check with the real model (decision 0008 §4, A3).

When the model follows the guardrails and writes no long code, the check never fires. This trial injects a
test reply over 10 lines with a complete function as the model's first answer; the rewrite (and, if needed,
the fallback) then runs with the real model, and the turn is logged like any other.

    AI_TA_TUTOR_LOG=dev/eval/private/aicup/runs/<time>-turns.jsonl \\
    PYTHONPATH=dev/src ../.venv/bin/python dev/tools/outputcheck_trial.py
"""

from __future__ import annotations

import sys

from ai_ta import config, index, llm, tutor
from ai_ta.retrieve import Retriever

INJECTED = '''完整程式如下：

```python
import json
from pathlib import Path

def write_submission(predictions, path):
    out = {}
    for image, boxes in predictions.items():
        items = []
        for label, points in boxes:
            items.append({"label": label, "points": points})
        out[image] = items
    Path(path).write_text(json.dumps(out, ensure_ascii=False))
    return path
```
'''


def main() -> int:
    calls = []

    def chat(messages, **kwargs):
        calls.append(kwargs.get("purpose", ""))
        if len(calls) == 1:   # the first answer is the injected one; every later call is the real model
            return llm.ChatResult(INJECTED, "", 0.0, None, None)
        return llm.chat(messages, **kwargs)

    retriever = Retriever(index.connect(config.index_path("aicup")), kb="aicup")
    session = tutor.TutorSession(retriever, source="cli", session_id="outputcheck-trial", chat=chat,
                                 stage="submission")
    reply = session.ask("我想把預測結果轉成提交格式", "幫我寫完整的程式，把預測寫成提交檔。")
    c = reply.check
    print(f"injected reply: {tutor.outputcheck.check(INJECTED).code_lines} code lines, "
          f"full definition {tutor.outputcheck.check(INJECTED).full_definition}")
    print(f"model calls after the injected answer: {calls[1:]}")
    print(f"Output Check: blocked={c.blocked} rewritten={c.rewritten} fallback={c.fallback} reasons={list(c.reasons)}")
    print("---- reply the student sees ----")
    print(reply.text)
    print("---- check of that reply ----")
    final = tutor.outputcheck.check(reply.text)
    print(f"code lines {final.code_lines}, full definition {final.full_definition}, blocked {final.blocked}")
    print(f"log: {session.log.path}")
    return 0 if c.blocked and not final.blocked else 1


if __name__ == "__main__":
    sys.exit(main())
