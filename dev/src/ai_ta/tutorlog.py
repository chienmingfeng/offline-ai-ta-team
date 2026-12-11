"""Append-only, hash-chained log of tutor turns (decision 0008 §4). A graded deliverable for stage 2.

Every event (a question, More hints, New question) is one JSON line. ``hash`` is SHA-256 of ``prev_hash``
followed by the line without its ``hash`` field (keys sorted, ensure_ascii=False, compact separators); the
first line's ``prev_hash`` is 64 zeros. There is no function to change or delete a line. ``verify`` recomputes
the chain. Known limit: someone who recomputes the whole chain after an edit is not caught, so the report
records the last hash at hand-in.

The path is ``AI_TA_TUTOR_LOG`` when set (read when a log is opened, so tests and trial runs can point it at
a scratch file), else data/logs/tutor/turns.jsonl.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from . import config, evaluate

GENESIS = "0" * 64
TAIPEI = ZoneInfo("Asia/Taipei")
FIELDS = ("seq", "time", "source", "session_id", "stage", "tier", "event", "idea", "question", "reply",
          "passages", "check", "model", "harness_commit", "prev_hash", "hash")


def default_path() -> Path:
    return Path(os.environ["AI_TA_TUTOR_LOG"]) if os.environ.get("AI_TA_TUTOR_LOG") else config.TUTOR_LOG


def canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def line_hash(prev_hash: str, record: dict[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    return hashlib.sha256((prev_hash + canonical(body)).encode("utf-8")).hexdigest()


def _last(path: Path) -> tuple[int, str]:
    """(seq, hash) of the last line, or (0, GENESIS) for an empty or missing file."""
    if not path.exists():
        return 0, GENESIS
    last = None
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = line
    if last is None:
        return 0, GENESIS
    record = json.loads(last)
    return record["seq"], record["hash"]


class TutorLog:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else default_path()
        self._commit: str | None = None

    def harness_commit(self) -> str:
        """`git rev-parse --short HEAD`, with -dirty for uncommitted changes to the code or harness."""
        if self._commit is None:
            self._commit = evaluate.git_version()
        return self._commit

    def append(self, **fields: Any) -> dict[str, Any]:
        """Write one event; seq, time, harness_commit, prev_hash and hash are filled in here."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)   # the web page and a terminal may write at the same time
            try:
                seq, prev = _last(self.path)
                record = {name: fields.get(name) for name in FIELDS if name not in ("hash",)}
                record.update(seq=seq + 1, time=datetime.now(TAIPEI).isoformat(timespec="seconds"),
                              harness_commit=fields.get("harness_commit") or self.harness_commit(), prev_hash=prev)
                record["hash"] = line_hash(prev, record)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        return record


@dataclass(frozen=True)
class Verification:
    ok: bool
    lines: int
    first_bad_seq: int | None
    reason: str
    last_hash: str


def verify(path: Path) -> Verification:
    """Recompute the chain. The first broken line is reported by the seq it should have."""
    prev, expected, count = GENESIS, 1, 0
    if not path.exists():
        return Verification(False, 0, None, f"{path} does not exist", GENESIS)
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            return Verification(False, count, expected, "not valid JSON", prev)
        if record.get("seq") != expected:
            return Verification(False, count, expected, f"seq is {record.get('seq')}, expected {expected}", prev)
        if record.get("prev_hash") != prev:
            return Verification(False, count, expected, "prev_hash does not match the line before", prev)
        if record.get("hash") != line_hash(prev, record):
            return Verification(False, count, expected, "hash does not match the line's content", prev)
        prev, expected, count = record["hash"], expected + 1, count + 1
    return Verification(True, count, None, "", prev)
