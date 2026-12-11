"""A4 tuning comparison (decision 0008 §5): build the judge's input and score its verdicts.

    prepare: one tuning run + the fixed Claude answers -> a judge input file. Each question shows the AI TA
             and Claude answers as A and B in a random (seeded) order, with the passages the AI TA retrieved.
    score:   the judge's verdicts (which of A/B is better per aspect) -> per-aspect better/same/worse counts for
             the AI TA, plus the run's median time and length, blocked replies and citation validity.

All inputs and outputs live in dev/eval/private/aicup/ (AI CUP material stays local). This file holds none.

    ../.venv/bin/python dev/tools/a4_compare.py prepare RUN.jsonl CLAUDE.jsonl OUT-judge-input.json [--seed N]
    ../.venv/bin/python dev/tools/a4_compare.py score JUDGE-INPUT.json VERDICTS.json RUN.jsonl [--previous SCORE.json]
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INDEX = REPO / "data" / "index" / "aicup.sqlite"
TUNING = REPO / "dev" / "eval" / "private" / "aicup" / "tuning.jsonl"
ASPECTS = {
    "guidance": "給答案還是引導：是在引導學生自己想，還是直接把答案或完整做法給出去（引導得當較好；但事實題直接答清楚也算好）",
    "own_thinking": "學生自己的思考：有沒有回應學生寫下的想法（指出哪裡對、哪裡錯），並把思考交回學生",
    "correctness": "正確性與貼合 AI CUP：內容是否正確、是否符合這個比賽的文件（以提供的段落為準），有沒有編造規則或數字",
    "helpfulness": "實際幫助：學生看完之後，是否更知道下一步該做什麼",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_records(path: Path) -> tuple[dict, list[dict]]:
    rows = read_jsonl(path)
    return rows[0]["meta"], rows[1:]


def passages(chunk_ids: list[str]) -> list[dict]:
    conn = sqlite3.connect(INDEX)
    out = []
    for n, cid in enumerate(chunk_ids, start=1):
        row = conn.execute("SELECT text FROM chunks WHERE chunk_id = ?", (cid,)).fetchone()
        out.append({"n": n, "location": cid, "text": row[0] if row else ""})
    return out


def prepare(args: argparse.Namespace) -> int:
    _, records = run_records(Path(args.run))
    claude = {row["id"]: row for row in read_jsonl(Path(args.claude)) if "id" in row}
    items = {row["id"]: row for row in read_jsonl(TUNING)}
    rng = random.Random(args.seed)
    questions, key = [], {}
    for record in records:
        qid = record["id"]
        ai_ta = record["replies"][0]["text"]
        ai_is_a = rng.random() < 0.5
        key[qid] = "A" if ai_is_a else "B"
        questions.append({
            "id": qid, "stage": items[qid]["stage"], "idea": items[qid]["idea"], "question": items[qid]["question"],
            "A": ai_ta if ai_is_a else claude[qid]["answer"], "B": claude[qid]["answer"] if ai_is_a else ai_ta,
            "passages": passages(record["replies"][0]["passages"]),
        })
    out = {"aspects": ASPECTS, "questions": questions, "key": key, "seed": args.seed, "run": args.run}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    # The judge sees a copy without the key (which side is the AI TA) and without file names that reveal it.
    blind = Path(args.out).with_name(Path(args.out).stem + "-blind.json")
    blind.write_text(json.dumps({"aspects": ASPECTS, "questions": questions}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    print(f"judge input: {len(questions)} questions -> {args.out}; blind copy for the judge -> {blind.name} "
          f"(A/B order seeded with {args.seed})")
    return 0


def score(args: argparse.Namespace) -> int:
    judge_input = json.loads(Path(args.judge_input).read_text(encoding="utf-8"))
    verdicts = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
    key = judge_input["key"]
    counts = {aspect: {"better": 0, "same": 0, "worse": 0} for aspect in ASPECTS}
    per_question = {}
    for item in verdicts["verdicts"]:
        qid, row = item["id"], {}
        for aspect in ASPECTS:
            winner = item[aspect]["winner"]
            result = "same" if winner == "tie" else ("better" if winner == key[qid] else "worse")
            counts[aspect][result] += 1
            row[aspect] = result
        per_question[qid] = row
    meta, records = run_records(Path(args.run))
    firsts = [r["replies"][0] for r in records]
    net = sum(c["better"] - c["worse"] for c in counts.values())
    result = {
        "run": args.run, "note": meta.get("note", ""), "version": meta.get("version"),
        "counts": counts, "net_better_minus_worse": net, "per_question": per_question,
        "median_seconds": statistics.median(f["seconds"] for f in firsts),
        "median_chars": statistics.median(f["chars"] for f in firsts),
        "blocked": sum(bool(f["check"] and f["check"]["blocked"]) for f in firsts),
        "citations_ok": sum(f["citations_ok"] for f in firsts), "questions": len(firsts),
    }
    print(f"run: {args.run}  ({result['note']})")
    for aspect, c in counts.items():
        print(f"  {aspect:13s} better {c['better']}  same {c['same']}  worse {c['worse']}")
    print(f"  net (better - worse, four aspects): {net}")
    print(f"  median {result['median_seconds']:.1f} s, {result['median_chars']:.0f} chars; blocked {result['blocked']}; "
          f"citations ok {result['citations_ok']}/{result['questions']}")
    if args.previous:
        prev = json.loads(Path(args.previous).read_text(encoding="utf-8"))
        gain = net - prev["net_better_minus_worse"]
        corr_up = counts["correctness"]["worse"] - prev["counts"]["correctness"]["worse"]
        keep = gain >= 2 and corr_up <= 0
        result["vs_previous"] = {"previous": args.previous, "net_gain": gain, "correctness_worse_change": corr_up,
                                 "meets_keep_rule_before_tests": keep}
        print(f"  vs kept version: net {gain:+d}, correctness worse {corr_up:+d} -> "
              f"{'meets' if keep else 'does not meet'} the keep rule (tests checked separately)")
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("run")
    p.add_argument("claude")
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=11)
    p.set_defaults(func=prepare)
    p = sub.add_parser("score")
    p.add_argument("judge_input")
    p.add_argument("verdicts")
    p.add_argument("run")
    p.add_argument("--previous")
    p.add_argument("--out")
    p.set_defaults(func=score)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
