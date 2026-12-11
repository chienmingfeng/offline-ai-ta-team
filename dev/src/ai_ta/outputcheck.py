"""Output Check for the AI CUP tutor (decision 0008 §4): a pure function, no model call.

A reply is blocked when it holds more than MAX_CODE_LINES lines of code or a complete Python definition.
``check`` is the fixed interface the tutor calls; a smarter checker (the advanced version, left for the final
project) can replace it without touching the caller.

- Code lines: non-blank lines inside ``` or ~~~ fences, plus lines outside fences that look like code
  (CODE_PATTERNS).
- Complete definition: a ``def`` / ``async def`` / ``class`` header followed by at least one non-blank line
  indented deeper, inside or outside fences; a one-line ``def f(): return x`` counts too. Python only, since
  the competition is in Python.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass

MAX_CODE_LINES = 10

FENCE = re.compile(r"^\s*(```|~~~)")
_VALUE = r"""([A-Za-z_][\w.]*\(.*\)|[\d.\-+]+|\[.*\]|\{.*\}|".*"|'.*'|None|True|False)"""
# Lines outside fences that count as code. Each needs ASCII syntax that prose does not use.
CODE_PATTERNS = (
    re.compile(r"^\s*import\s+[A-Za-z_][\w.]*(\s+as\s+\w+)?(\s*,\s*[\w.]+)*\s*$"),
    re.compile(r"^\s*from\s+[\w.]+\s+import\s+[\w*(]"),
    re.compile(r"^\s*(async\s+)?def\s+\w+\s*\("),
    re.compile(r"^\s*class\s+\w+\s*(\(.*\))?\s*:"),
    re.compile(r"^\s*return(\s+[A-Za-z0-9_\[\](\-\"'.{]|\s*$)"),   # not 「return 值是什麼」
    re.compile(r"^\s*for\s+[\w, ()]+\s+in\s+.+:\s*$"),
    re.compile(r"^\s*while\s+.+:\s*$"),
    re.compile(r"^\s*(if|elif)\s+.+:\s*$"),
    re.compile(r"^\s*else\s*:\s*$"),
    re.compile(r"^\s*with\s+.+\s+as\s+\w+\s*:\s*$"),
    re.compile(r"^\s*try\s*:\s*$"),
    re.compile(r"^\s*except(\s+.+)?\s*:\s*$"),
    re.compile(r"^\s*print\("),
    # assignment from a call or literal, e.g. `model = Net(3)` or `best, waited = 0, 0`
    re.compile(r"^\s*[A-Za-z_][\w.\[\]]*(\s*,\s*[A-Za-z_][\w.]*)*\s*[+\-*/]?=\s*"
               rf"{_VALUE}(\s*,\s*{_VALUE})*\s*(#.*)?$"),
)
DEF_HEADER = re.compile(r"^(\s*)(async\s+def|def|class)\s+\w+.*:\s*(#.*)?$")
ONE_LINE_DEF = re.compile(r"^\s*(async\s+)?def\s+\w+\s*\(.*\)\s*(->\s*[^:]+)?:\s*[^\s#]")

FALLBACK_NOTE = "（程式碼超過 10 行或是完整函式，已經拿掉。可以按 More hints，或說說你打算怎麼寫。）"
FALLBACK_TEXT = ("這一題的回答幾乎都是程式碼，超過助教能給的範圍（程式最多 10 行，不能是完整的函式或 class），所以拿掉了。"
                 "可以先說說你打算怎麼寫、卡在哪一步，或按 More hints 拿下一層的提示。")
MIN_REMAINING_CHARS = 40   # less prose than this after stripping code reads as nothing; show FALLBACK_TEXT


@dataclass(frozen=True)
class CheckResult:
    code_lines: int
    full_definition: bool

    @property
    def blocked(self) -> bool:
        return self.code_lines > MAX_CODE_LINES or self.full_definition

    def reasons(self) -> list[str]:
        reasons = []
        if self.code_lines > MAX_CODE_LINES:
            reasons.append(f"程式碼有 {self.code_lines} 行，超過 {MAX_CODE_LINES} 行")
        if self.full_definition:
            reasons.append("含有完整的函式或 class 定義")
        return reasons


def is_code_line(line: str) -> bool:
    return any(p.match(line) for p in CODE_PATTERNS)


def _fenced(lines: list[str]) -> list[bool]:
    """Whether each line is inside a fence (the fence lines themselves count as inside)."""
    inside, marks = False, []
    for line in lines:
        if FENCE.match(line):
            marks.append(True)
            inside = not inside
        else:
            marks.append(inside)
    return marks


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def has_full_definition(text: str) -> bool:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if ONE_LINE_DEF.match(line):
            return True
        if not DEF_HEADER.match(line):
            continue
        for later in lines[i + 1:]:
            if not later.strip() or FENCE.match(later):
                continue
            if _indent(later) > _indent(line):
                return True
            break
    return False


def check(text: str) -> CheckResult:
    """The fixed interface: count code lines and look for a complete definition."""
    lines = text.splitlines()
    fenced = _fenced(lines)
    count = sum(1 for line, inside in zip(lines, fenced)
                if line.strip() and ((inside and not FENCE.match(line)) or (not inside and is_code_line(line))))
    return CheckResult(count, has_full_definition(text))


def strip_code(text: str) -> str:
    """Drop fenced blocks and code-looking lines (with the indented lines that follow them)."""
    lines = text.splitlines()
    fenced = _fenced(lines)
    kept, dropping_body_of = [], None
    for line, inside in zip(lines, fenced):
        if inside:
            continue
        if dropping_body_of is not None and line.strip() and _indent(line) > dropping_body_of:
            continue
        dropping_body_of = None
        if is_code_line(line):
            dropping_body_of = _indent(line)
            continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


@dataclass(frozen=True)
class Enforced:
    reply: str               # what the student sees
    code_lines: int          # of the first reply
    full_definition: bool    # of the first reply
    blocked: bool
    rewritten: bool
    fallback: bool
    reasons: tuple[str, ...] = ()

    def record(self) -> dict:
        """The log's `check` field (decision 0008 §4)."""
        data = asdict(self)
        return {k: data[k] for k in ("code_lines", "full_definition", "blocked", "rewritten", "fallback")}


def enforce(reply: str, rewrite: Callable[[str, list[str]], str]) -> Enforced:
    """Check; if blocked, ask ``rewrite(reply, reasons)`` once and check again; if still blocked, strip the code."""
    first = check(reply)
    if not first.blocked:
        return Enforced(reply, first.code_lines, first.full_definition, False, False, False)
    reasons = first.reasons()
    rewritten = rewrite(reply, reasons)
    if not check(rewritten).blocked:
        return Enforced(rewritten, first.code_lines, first.full_definition, True, True, False, tuple(reasons))
    stripped = strip_code(rewritten)
    final = FALLBACK_TEXT if len(stripped) < MIN_REMAINING_CHARS else f"{stripped}\n\n{FALLBACK_NOTE}"
    return Enforced(final, first.code_lines, first.full_definition, True, True, True, tuple(reasons))
