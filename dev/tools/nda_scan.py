"""Scan staged files (and optionally a commit message) for AI CUP material covered by the NDA (decision 0008 §6).

What counts as a match:

- hex32: a 32-character hexadecimal string (an md5 checksum)
- image: an image file name (.jpg, .jpeg, .png, .bmp, .tif, .tiff, .webp), unless the name is a file tracked in
  this repo (the README's own screenshots)
- score: a number with at least 4 decimal places that also appears in AICUP2026/submissions/LOG.md
- kit-text: any 30 characters identical to the official evaluation kit README (whitespace-only and table-rule
  windows are skipped: they carry no text)

The LOG and the kit README are read when the script runs, so this file holds none of their content.
Run it from the repo root after `git add`:

    ../.venv/bin/python dev/tools/nda_scan.py [--message "commit message"] [--files PATH ...]

It prints "nda_scan: 0 matches" and exits 0, or lists every match (file, line, type) and exits 1.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AICUP = REPO.parent / "AICUP2026"
LOG = AICUP / "submissions" / "LOG.md"
KIT_README = AICUP / "data" / "raw" / "evaluation_kit" / "README.md"

HEX32 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])")
IMAGE = re.compile(r"[\w.\-]+\.(?:jpe?g|png|bmp|tiff?|webp)\b", re.IGNORECASE)
DECIMAL = re.compile(r"(?<![\d.])\d+\.\d{4,}(?![\d])")
WINDOW = 30
WORD = re.compile(r"[0-9A-Za-z㐀-鿿]")
MIN_WORD_CHARS = 8  # a window needs this much real text to count as copied prose


@dataclass(frozen=True)
class Match:
    file: str
    line: int
    kind: str
    text: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.kind}: {self.text}"


@dataclass(frozen=True)
class Rules:
    scores: frozenset[str]
    kit_windows: frozenset[str]
    own_files: frozenset[str]   # base names of files tracked in this repo


def windows(text: str, size: int = WINDOW) -> set[str]:
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def load_rules(log: Path = LOG, kit: Path = KIT_README) -> Rules:
    missing = [str(p) for p in (log, kit) if not p.exists()]
    if missing:
        raise SystemExit(f"nda_scan: cannot read {', '.join(missing)}; the scan needs them")
    scores = frozenset(DECIMAL.findall(log.read_text(encoding="utf-8")))
    kit_windows = frozenset(w for w in windows(kit.read_text(encoding="utf-8"))
                            if len(WORD.findall(w)) >= MIN_WORD_CHARS)
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True).stdout.split()
    return Rules(scores, kit_windows, frozenset(Path(f).name for f in tracked))


def scan_text(name: str, text: str, rules: Rules) -> list[Match]:
    found: list[Match] = []
    for number, line in enumerate(text.splitlines(), start=1):
        found += [Match(name, number, "hex32", m.group(0)) for m in HEX32.finditer(line)]
        found += [Match(name, number, "image", m.group(0)) for m in IMAGE.finditer(line)
                  if m.group(0) not in rules.own_files]
        found += [Match(name, number, "score", m.group(0)) for m in DECIMAL.finditer(line)
                  if m.group(0) in rules.scores]
    reported_lines: set[int] = set()
    for i in range(len(text) - WINDOW + 1):
        window = text[i : i + WINDOW]
        if window in rules.kit_windows:
            line = text.count("\n", 0, i) + 1
            if line not in reported_lines:
                reported_lines.add(line)
                found.append(Match(name, line, "kit-text", window.replace("\n", "⏎")))
    return found


def staged_files() -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                         capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def staged_text(path: str) -> str | None:
    """The staged version of a file, or None for binary content."""
    data = subprocess.run(["git", "-C", str(REPO), "show", f":{path}"], capture_output=True, check=True).stdout
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--message", help="also scan this commit message")
    parser.add_argument("--files", nargs="*", help="scan these working-tree files instead of the staged ones")
    args = parser.parse_args(argv)
    rules = load_rules()
    matches: list[Match] = []
    names = args.files if args.files is not None else staged_files()
    for name in names:
        text = Path(name).read_text(encoding="utf-8", errors="replace") if args.files is not None else staged_text(name)
        if text is not None:
            matches += scan_text(name, text, rules)
    if args.message:
        matches += scan_text("(commit message)", args.message, rules)
    scope = f"{len(names)} files" + (" + commit message" if args.message else "")
    if not matches:
        print(f"nda_scan: 0 matches ({scope})")
        return 0
    for match in matches:
        print(match)
    print(f"nda_scan: {len(matches)} matches ({scope})")
    return 1


if __name__ == "__main__":
    sys.exit(main())
