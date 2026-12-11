"""Command line entry point: ``python -m ai_ta <command>``."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from . import config, evaluate, explain, index, ingest, learner, llm, practice, review, tutor, tutorlog
from .ingest import Chunk
from .retrieve import Retriever

console = Console()
MIN_QUIZ_SECTION_CHARS = 200  # sections shorter than this rarely support a real question


def cmd_index(args: argparse.Namespace) -> int:
    manifest = ingest.load_manifest(config.manifest_path(args.kb))
    chunks = ingest.load_chunks(manifest)
    with index.connect(config.index_path(args.kb)) as conn:
        count = index.rebuild(conn, chunks)
    by_kind = Counter(c.chunking for c in chunks)
    files = len({c.file for c in chunks})
    console.print(f"indexed {count} chunks from {files} notes: {dict(by_kind)}")
    heading = [c for c in chunks if c.chunking == "heading"]
    if heading:
        longest = max(heading, key=lambda c: len(c.text))
        console.print(f"longest heading chunk: {len(longest.text)} characters ({longest.chunk_id})")
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    models = config.EMBEDDING_MODELS if args.model == "all" else (args.model,)
    chunkings = ("heading", "fixed") if args.chunking == "all" else (args.chunking,)
    # The AI CUP index must not lose text to silent truncation (decision 0008 §2): Ollama fails instead.
    truncate = False if args.kb != "course" else None
    with index.connect(config.index_path(args.kb)) as conn:
        for model in models:
            for chunking in chunkings:
                added = index.embed_chunks(conn, model, chunking, truncate=truncate)
                console.print(f"{model} / {chunking}: embedded {added} new chunks"
                              + ("" if truncate is None else f" (truncate: {str(truncate).lower()})"))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    with index.connect(config.index_path(args.kb)) as conn:
        retriever = Retriever(conn, chunking=args.chunking, model=args.model, kb=args.kb)
        for rank, hit in enumerate(retriever.search(args.query, k=args.k, method=args.method), start=1):
            pages = "、".join(dict.fromkeys(link.label for link in hit.chunk.page_links))
            console.print(f"[bold]{rank}.[/bold] {hit.chunk.location}  [dim]({hit.score:.3f})[/dim]")
            console.print(f"   [dim]{hit.chunk.file}{'  ' + pages if pages else ''}[/dim]")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    with index.connect() as conn:
        retriever = Retriever(conn, model=args.model)
        result = explain.answer(args.question, retriever, k=args.k)
    console.print(Markdown(result.answer))
    console.print("\n[bold]出處[/bold]")
    for line in explain.sources(result):
        console.print(f"  {line}")
    if not result.check.ok:
        console.print("[yellow]出處標記不完整，請對照筆記確認。[/yellow]")
    if result.unresolved:
        console.print("[yellow]回答裡的數字和程式計算結果對不上，請以出處 [1] 的程式計算結果為準。[/yellow]")
    if result.calculation and result.calculation.partial:
        console.print("[yellow]計算器只算了前面幾步，之後的數字沒有經過程式驗算。[/yellow]")
    elif result.calculation and result.calculation.error:
        console.print("[yellow]計算器沒有算出結果，回答裡的數字沒有經過程式驗算。[/yellow]")
    kind = result.route.type if result.route else "未判斷"
    console.print(f"[dim]題型 {kind}，{result.total_seconds:.1f} 秒，{len(result.answer)} 字[/dim]")
    return 0


def _pick_point(retriever: Retriever, states: dict[str, learner.PointState], topic: str | None) -> Chunk:
    by_id = {c.chunk_id: c for c in retriever.chunks.values()}
    if topic:
        candidates = [h.chunk for h in retriever.search(topic, k=8)
                      if len(h.chunk.text) >= MIN_QUIZ_SECTION_CHARS]
        if not candidates:
            raise SystemExit(f"找不到和「{topic}」相關、內容夠長的筆記段落。")
        # Prefer the relevant section practiced least often.
        return min(candidates, key=lambda c: states[c.chunk_id].attempts if c.chunk_id in states else 0)
    for state in learner.due_points(states) + learner.weak_points(states):
        if state.knowledge_point in by_id:
            return by_id[state.knowledge_point]
    raise SystemExit("目前沒有到期或常錯的知識點，請用 --topic 指定要練習的主題。")


def _read_answer(quiz: practice.QuizItem) -> str:
    prompt = "你的答案（輸入「提示」看提示，「放棄」看答案）："
    answer = console.input(prompt).strip()
    if answer == "提示":
        console.print(f"[cyan]提示：{quiz.hint}[/cyan]")
        answer = console.input(prompt).strip()
    return answer


def cmd_quiz(args: argparse.Namespace) -> int:
    with index.connect() as conn:
        retriever = Retriever(conn, model=args.model)
        for n in range(1, args.n + 1):
            states = learner.derive_state(learner.load_events())
            chunk = _pick_point(retriever, states, args.topic)
            attempts = states[chunk.chunk_id].attempts if chunk.chunk_id in states else 0
            bloom = practice.bloom_for(attempts)
            quiz = practice.make_question(chunk, bloom)
            console.print(f"\n[bold]第 {n} 題（{quiz.bloom_level}）[/bold]  [dim]{chunk.location}[/dim]")
            console.print(Markdown(quiz.question))
            answer = _read_answer(quiz)
            result = practice.grade(chunk, quiz, answer)
            console.print(f"\n[bold]{result.label}[/bold]")
            for part in result.correct_parts:
                console.print(f"  [green]✓[/green] {part}")
            for part in result.wrong_parts:
                console.print(f"  [red]✗[/red] {part}")
            console.print(Markdown(result.feedback))
            console.print("[bold]參考要點[/bold]")
            for point in quiz.reference_points:
                console.print(f"  - {point}")
            pages = "、".join(dict.fromkeys(link.label for link in chunk.page_links))
            console.print(f"[dim]出處：{chunk.location}{'（' + pages + '）' if pages else ''}[/dim]")
            learner.record(learner.Event(chunk.chunk_id, chunk.location, quiz.bloom_level, quiz.question,
                                         answer, result.label))
            state = learner.derive_state(learner.load_events())[chunk.chunk_id]
            console.print(f"[dim]掌握度 {state.mastery:.0%}，下次複習 {state.due.astimezone():%m/%d %H:%M}[/dim]")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    """A review session in the terminal: the same session the web page runs (decision 0007)."""
    with index.connect() as conn:
        session = review.ReviewSession(Retriever(conn, model=args.model))
        console.print(Markdown(session.opening().markdown))
        while True:
            try:
                text = console.input("\n[bold]>[/bold] ").strip()
            except EOFError:
                break
            if review.is_end(text):
                break
            for reply in session.handle(text):
                console.print(Markdown(reply.markdown))
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    """The review session on a local web page; imported here so other commands do not load Gradio."""
    from . import web
    web.launch(port=args.port, open_browser=args.open)
    return 0


def cmd_progress(args: argparse.Namespace) -> int:
    states = learner.derive_state(learner.load_events())
    if not states:
        console.print("還沒有練習紀錄。")
        return 0
    table = Table(title="知識點")
    for column in ("知識點", "練習次數", "掌握度", "下次複習"):
        table.add_column(column)
    weak = {s.knowledge_point for s in learner.weak_points(states)}
    for s in sorted(states.values(), key=lambda s: s.mastery):
        mark = " [red](常錯)[/red]" if s.knowledge_point in weak else ""
        table.add_row(s.location + mark, str(s.attempts), f"{s.mastery:.0%}", f"{s.due.astimezone():%m/%d %H:%M}")
    console.print(table)
    return 0


def _eval_items(args: argparse.Namespace) -> tuple[list[dict], dict[str, dict]]:
    """The questions to run, plus every question by id so follow-ups can find the turns they follow."""
    if args.split != "dev" and not args.allow_test:
        raise SystemExit("The test split is held out until step 7 (decision 0006); add --allow-test to run it.")
    args.sets = args.sets or list(evaluate.EVAL_SETS)
    missing = [name for name in args.sets if not evaluate.EVAL_SETS[name].exists()]
    if missing:
        console.print(f"[yellow]skipped sets without a local file: {', '.join(missing)}[/yellow]")
    items = evaluate.load_items(args.sets, args.split)
    if args.ids:
        wanted = args.ids.split(",")
        unknown = sorted(set(wanted) - {item["id"] for item in items})
        if unknown:
            raise SystemExit(f"Not in the chosen sets and split: {', '.join(unknown)}")
        items = [item for item in items if item["id"] in wanted]
    if not items:
        raise SystemExit("No questions in the chosen sets and split.")
    return items, {item["id"]: item for item in evaluate.load_items(args.sets, "all")}


def _check_gold(conn, items: list[dict]) -> None:
    missing = evaluate.missing_gold(conn, items)
    if missing:
        lines = "\n".join(f"  {item_id}: {', '.join(gold)}" for item_id, gold in missing.items())
        raise SystemExit(f"Gold sections missing from the index (renamed headings?); fix the eval set:\n{lines}")


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    if args.set_file:
        return _eval_retrieval_file(args)
    if args.kb != "course":
        raise SystemExit("--kb other than course needs --set-file (the built-in sets are about the course notes).")
    items, by_id = _eval_items(args)
    models = config.EMBEDDING_MODELS if args.models == "all" else tuple(args.models.split(","))
    scores = []
    with index.connect() as conn:
        _check_gold(conn, items)
        for chunking in args.chunkings.split(","):
            for method in args.methods.split(","):
                # Keyword search does not use the embedding model, so it runs once per chunking.
                for model in models[:1] if method == "keyword" else models:
                    try:
                        scores.append(evaluate.score_retrieval(conn, items, chunking=chunking, method=method,
                                                               model=model, k=args.k, by_id=by_id))
                    except LookupError as exc:
                        console.print(f"[yellow]skipped {model} / {chunking} / {method}: {exc}[/yellow]")
    table = Table(title=f"Retrieval on {len(items)} {args.split} questions from {', '.join(args.sets)} (top {args.k})")
    for column in ("chunking", "method", "embedding model", f"recall@{args.k}", "MRR", "missed"):
        table.add_column(column)
    for s in scores:
        model = "—" if s.method == "keyword" else s.model
        table.add_row(s.chunking, s.method, model, f"{s.recall_at_k:.2f}", f"{s.mrr:.2f}", " ".join(s.misses))
    console.print(table)
    out = evaluate.run_path("retrieval", ".json")
    out.write_text(json.dumps({"version": evaluate.git_version(), "ollama": llm.ollama_version(), "k": args.k,
                               "sets": args.sets, "split": args.split,
                               "questions": len(items), "scores": [s.__dict__ for s in scores]},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[dim]saved {out.relative_to(config.REPO_ROOT)}[/dim]")
    return 0


def _eval_retrieval_file(args: argparse.Namespace) -> int:
    """Score a set file with fields id, category, question, gold (heading chunk ids); hit = any gold in top k."""
    path = Path(args.set_file)
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    with index.connect(config.index_path(args.kb)) as conn:
        retriever = Retriever(conn, model=args.models.split(",")[0], kb=args.kb)
        known = {c.chunk_id for c in retriever.chunks.values()}
        missing = {i["id"]: [g for g in i["gold"] if g not in known] for i in items}
        missing = {k: v for k, v in missing.items() if v}
        if missing:
            raise SystemExit("Gold sections missing from the index:\n" +
                             "\n".join(f"  {k}: {', '.join(v)}" for k, v in missing.items()))
        for item in items:
            hits = retriever.search(item["question"], k=args.k, method="vector")
            ranked = [h.chunk.chunk_id for h in hits]
            rank = next((r for r, cid in enumerate(ranked, start=1) if cid in item["gold"]), None)
            files = Counter(h.chunk.file for h in hits)
            rows.append({"id": item["id"], "category": item["category"], "rank": rank, "top": ranked,
                         "top_file_share": files.most_common(1)[0]})
    table = Table(title=f"Retrieval on {path.name} ({len(items)} questions, top {args.k}, kb {args.kb})")
    for column in ("id", "category", "rank", "most common file in top k"):
        table.add_column(column)
    for r in rows:
        file, n = r["top_file_share"]
        table.add_row(r["id"], r["category"], str(r["rank"] or "miss"), f"{file} ({n}/{args.k})")
    console.print(table)
    hit = sum(bool(r["rank"]) for r in rows)
    by_cat: dict[str, list[int]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(bool(r["rank"]))
    console.print(f"hits in top {args.k}: {hit}/{len(rows)}; by category: "
                  + ", ".join(f"{c} {sum(v)}/{len(v)}" for c, v in by_cat.items()))
    out_dir = config.runs_dir(args.kb)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{time.strftime('%Y-%m-%d-%H%M')}-retrieval.json"
    out.write_text(json.dumps({"version": evaluate.git_version(), "ollama": llm.ollama_version(), "kb": args.kb,
                               "k": args.k, "set_file": str(path), "hits": hit, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[dim]saved {out.relative_to(config.REPO_ROOT)}[/dim]")
    return 0


def _explain_record(item: dict, retriever: Retriever, args: argparse.Namespace, by_id: dict[str, dict],
                    baseline_answers: dict[str, str]) -> dict:
    history = []
    chain, parent = [], item.get("follow_up_of")
    while parent:
        chain.insert(0, by_id[parent])
        parent = by_id[parent].get("follow_up_of")
    for earlier in chain:  # fixed prefix: the original turns as they happened (decision 0003)
        history += [{"role": "user", "content": earlier["question_as_asked"]},
                    {"role": "assistant", "content": baseline_answers.get(earlier["id"], "")}]
    result = explain.answer(evaluate.question_text(item), retriever, k=args.k, history=history,
                            retrieval_query=evaluate.retrieval_query(item, by_id))
    gold = set(item["gold_sections"])
    calc_run = result.calculation
    return {
        "id": item["id"], "set": item["set"], "type": item["type"], "answer": result.answer,
        "chars": len(result.answer), "total_seconds": round(result.total_seconds, 2),
        "retrieval_seconds": round(result.retrieval_seconds, 2),
        "generation_seconds": round(result.generation_seconds, 2),
        "prompt_tokens": result.prompt_tokens, "output_tokens": result.output_tokens,
        "retrieved": [h.chunk.chunk_id for h in result.hits],
        "retrieved_gold": [h.chunk.chunk_id in gold for h in result.hits],
        "cited": list(result.check.cited), "citations_ok": result.check.ok,
        "refused": result.check.refused, "retries": result.retries, "retry_reasons": result.retry_reasons,
        "unresolved": result.unresolved,
        # The check flow lists 筆記沒寫 verdicts on purpose, so only explanations are counted.
        "gap_remarks": [] if result.claim_check else evaluate.gap_remarks(result.answer),
        "history_turns": len(chain),
        "route": result.route.type if result.route else None,
        "route_seconds": round(result.route_seconds, 2),
        "calc_program": calc_run.program if calc_run else "",
        "calc_seconds": round(calc_run.seconds, 2) if calc_run else 0.0,
        "calc_value": calc_run.value if calc_run else None,
        "calc_steps": [step.text() for step in calc_run.steps] if calc_run else [],
        "calc_error": calc_run.error if calc_run else None,
        "calc_rewrites": calc_run.rewrites if calc_run else 0,
        "claims": [c.model_dump() for c in result.claim_check.claims] if result.claim_check else None,
    }


OLLAMA_RETRY_PAUSE = 10  # seconds before retrying a question after Ollama dropped the request


def cmd_eval_explain(args: argparse.Namespace) -> int:
    items, by_id = _eval_items(args)
    baseline_answers = evaluate.load_baseline_answers()
    out = evaluate.run_path("explain")
    private_out = evaluate.PRIVATE_DIR / "runs" / out.name
    # Recorded before the run, so later edits or commits cannot be mistaken for the version that ran.
    meta = {"version": evaluate.git_version(), "ollama": llm.ollama_version(), "model": config.GENERATION_MODEL,
            "embedding_model": args.model,
            "chunking": args.chunking, "k": args.k, "options": explain.OPTIONS,
            "think_steps": sorted(config.THINK_STEPS),
            "sets": args.sets, "split": args.split, "questions": len(items)}
    kept_private = [item["id"] for item in items if evaluate.is_private(item)]
    # Every answer is saved as soon as it exists, so a crash partway through keeps what already ran.
    _write_run(out, {**meta, "kept_private": kept_private}, [])
    if kept_private:
        _write_run(private_out, meta, [])
    records = []
    with index.connect() as conn:
        _check_gold(conn, items)
        retriever = Retriever(conn, chunking=args.chunking, model=args.model)
        # Load both models before timing anything; cold starts are reported separately.
        retriever.search("暖機", k=1)
        llm.chat([{"role": "user", "content": "請回覆「好」。"}], options={"num_predict": 5}, purpose="warmup")
        for item in items:
            try:
                record = _explain_record(item, retriever, args, by_id, baseline_answers)
            except llm.OllamaError as exc:
                console.print(f"[yellow]{item['id']}: Ollama dropped the request, retrying once: {exc}[/yellow]")
                time.sleep(OLLAMA_RETRY_PAUSE)
                try:
                    record = _explain_record(item, retriever, args, by_id, baseline_answers)
                    record["ollama_retry"] = str(exc)  # its time may include reloading the model
                except llm.OllamaError as again:
                    record = {"id": item["id"], "set": item["set"], "type": item["type"], "error": str(again)}
            records.append(record)
            with (private_out if evaluate.is_private(item) else out).open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if "error" in record:
                console.print(f"[red]{item['id']}: failed twice, recorded as an error[/red]")
                continue
            calc_status = "failed" if not record["calc_steps"] else "partial" if record["calc_error"] else "ok"
            calc_run_note = "" if not record["calc_program"] else (
                f"  calc {calc_status}" + (" after rewrite" if record["calc_rewrites"] else ""))
            console.print(f"{item['id']}: {record['total_seconds']:5.1f} s  {record['chars']:4d} 字  "
                          f"cited {record['cited']}  ok={record['citations_ok']}{calc_run_note}")
    if kept_private:
        console.print(f"[dim]{len(kept_private)} answers to private questions saved in "
                      f"{private_out.relative_to(config.REPO_ROOT)}[/dim]")
    failed = [r["id"] for r in records if "error" in r]
    records = [r for r in records if "error" not in r]
    if failed:
        console.print(f"[red]{len(failed)} questions failed: {' '.join(failed)}[/red]")
    if not records:
        return 1
    seconds = [r["total_seconds"] for r in records]
    chars = [r["chars"] for r in records]
    console.print(f"\nAI TA: median {statistics.median(seconds):.1f} s, {statistics.median(chars):.0f} 字; "
                  f"citations ok {sum(r['citations_ok'] for r in records)}/{len(records)}; "
                  f"refusals {sum(r['refused'] for r in records)}")
    explanations = [r for r in records if not r["claims"]]
    console.print(f"Gap remarks (「筆記沒有提到……」) in {sum(bool(r['gap_remarks']) for r in explanations)}"
                  f"/{len(explanations)} explanation answers")
    for name in dict.fromkeys(r["set"] for r in records):
        subset = [r for r in records if r["set"] == name]
        median_seconds = statistics.median(r["total_seconds"] for r in subset)
        median_chars = statistics.median(r["chars"] for r in subset)
        console.print(f"  {name}: {len(subset)} questions, median {median_seconds:.1f} s, {median_chars:.0f} 字")
    measured = [i for i in items if i.get("baseline")]  # only midterm-baseline has the plane-time answers
    if measured:
        console.print(f"Baseline on {len(measured)} questions: "
                      f"median {statistics.median(i['baseline']['seconds'] for i in measured):.1f} s, "
                      f"{statistics.median(i['baseline']['answer_chars'] for i in measured):.0f} 字")
    typed = [(r, by_id[r["id"]]["type"]) for r in records if by_id[r["id"]]["type"] != "follow-up" and r["route"]]
    if typed:
        console.print(f"Routing matched the labelled type on {sum(r['route'] == t for r, t in typed)}/{len(typed)}"
                      " non-follow-up questions")
    console.print(f"[dim]saved {out.relative_to(config.REPO_ROOT)}[/dim]")
    return 0


def _write_run(path: Path, meta: dict, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _aicup_retriever(conn_holder: list) -> Retriever:
    path = config.index_path("aicup")
    if not path.exists():
        raise SystemExit("No AI CUP index yet: run `index --kb aicup` and `embed --kb aicup` first.")
    conn = index.connect(path)
    conn_holder.append(conn)
    return Retriever(conn, kb="aicup")


def _print_tutor_reply(reply: tutor.TutorReply) -> None:
    console.print(f"\n[bold]第 {reply.tier} 層[/bold]")
    console.print(Markdown(reply.text))
    if reply.passages:
        console.print("[bold]出處[/bold]")
        for line in reply.sources():
            console.print(f"  {line}")
    if reply.check:
        c = reply.check
        console.print(f"[dim]Output Check：程式碼 {c.code_lines} 行，完整定義 {'有' if c.full_definition else '無'}，"
                      f"擋下 {'是' if c.blocked else '否'}，改寫 {'是' if c.rewritten else '否'}，"
                      f"退路 {'是' if c.fallback else '否'}；出處編號 {'正確' if reply.citations_ok else '有誤'}"
                      f"{'（重試過）' if reply.citation_retry else ''}；{reply.seconds:.1f} 秒，{len(reply.text)} 字[/dim]")


def cmd_tutor(args: argparse.Namespace) -> int:
    """The AI CUP tutor in the terminal: your idea first, then the question (decision 0008 §4)."""
    conns: list = []
    session = tutor.TutorSession(_aicup_retriever(conns), source="cli", stage=args.stage)
    console.print(f"AI CUP 引導模式，階段：{tutor.STAGE_NAMES[session.stage]}。指令：/stage <名稱>、/more、/new、/quit"
                  f"（階段：{'、'.join(tutor.STAGES)}）")
    while True:
        try:
            idea = console.input(f"\n[bold]你的想法（第 {session.tier} 層）>[/bold] ").strip()
        except EOFError:
            break
        if idea in ("/quit", "/exit"):
            break
        if idea == "/more":
            _print_tutor_reply(session.more())
            continue
        if idea == "/new":
            console.print(session.new_question())
            continue
        if idea.startswith("/stage"):
            try:
                session.set_stage(idea.split(maxsplit=1)[1].strip())
                console.print(f"階段：{tutor.STAGE_NAMES[session.stage]}")
            except (IndexError, ValueError):
                console.print(f"階段要是 {'、'.join(tutor.STAGES)} 其中之一。")
            continue
        if not idea:
            console.print(tutor.IDEA_REQUIRED)
            continue
        try:
            question = console.input("[bold]問題>[/bold] ").strip()
        except EOFError:
            break
        if not question:
            console.print("請輸入問題。")
            continue
        _print_tutor_reply(session.ask(idea, question))
    return 0


def cmd_tutor_ask(args: argparse.Namespace) -> int:
    """One question, then --more N presses of More hints; prints every tier's answer."""
    conns: list = []
    session = tutor.TutorSession(_aicup_retriever(conns), source="cli", stage=args.stage)
    try:
        _print_tutor_reply(session.ask(args.idea, args.question))
    except tutor.IdeaRequired as exc:
        console.print(str(exc))
        return 2
    for _ in range(args.more):
        _print_tutor_reply(session.more())
    console.print(f"[dim]log: {session.log.path}[/dim]")
    return 0


def cmd_tutor_verify(args: argparse.Namespace) -> int:
    path = Path(args.log) if args.log else tutorlog.default_path()
    result = tutorlog.verify(path)
    if result.ok:
        console.print(f"tutor-verify: OK, {result.lines} lines, chain intact; last hash {result.last_hash}")
        return 0
    console.print(f"tutor-verify: BROKEN at seq {result.first_bad_seq}: {result.reason} "
                  f"({result.lines} lines verified before it)")
    return 1


def cmd_eval_tutor(args: argparse.Namespace) -> int:
    """Run a question set through the tutor; each item has stage, idea, question (and optional more)."""
    items = [json.loads(line) for line in Path(args.set).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    conns: list = []
    retriever = _aicup_retriever(conns)
    # Eval turns are not the student's own record: without AI_TA_TUTOR_LOG they go next to the results file.
    log = tutorlog.TutorLog(None if os.environ.get("AI_TA_TUTOR_LOG") else out.with_name(out.stem + "-turns.jsonl"))
    meta = {"version": evaluate.git_version(), "ollama": llm.ollama_version(), "model": config.GENERATION_MODEL,
            "embedding_model": config.EMBEDDING_MODEL, "k": tutor.K, "options": tutor.OPTIONS,
            "set": args.set, "questions": len(items), "log": str(log.path), "note": args.note or ""}
    _write_run(out, meta, [])
    retriever.search("暖機", k=1)
    llm.chat([{"role": "user", "content": "請回覆「好」。"}], options={"num_predict": 5}, purpose="warmup")
    records = []
    for item in items:
        session = tutor.TutorSession(retriever, source="eval", session_id=f"eval-{item['id']}", log=log,
                                     stage=item["stage"])
        replies = [session.ask(item["idea"], item["question"])]
        replies += [session.more() for _ in range(item.get("more", 0))]
        record = {"id": item["id"], "stage": item["stage"], "replies": [
            {"tier": r.tier, "text": r.text, "chars": len(r.text), "seconds": round(r.seconds, 2),
             "citations_ok": r.citations_ok, "citation_retry": r.citation_retry,
             "cited": list(explain.check_citations(r.text, len(r.passages)).cited),
             "check": r.check.record() if r.check else None,
             "passages": [c.chunk_id for c in r.passages]} for r in replies]}
        records.append(record)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        first = record["replies"][0]
        console.print(f"{item['id']}: {first['seconds']:5.1f} s  {first['chars']:4d} 字  cited {first['cited']}  "
                      f"blocked={first['check']['blocked']}")
    firsts = [r["replies"][0] for r in records]
    console.print(f"median {statistics.median(f['seconds'] for f in firsts):.1f} s, "
                  f"{statistics.median(f['chars'] for f in firsts):.0f} 字; citations ok "
                  f"{sum(f['citations_ok'] for f in firsts)}/{len(firsts)}; blocked "
                  f"{sum(f['check']['blocked'] for f in firsts)}")
    console.print(f"[dim]saved {out}[/dim]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai_ta", description="Offline AI TA for course review")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="cut the notes into chunks and build the keyword index")
    _add_kb(p)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("embed", help="compute embeddings for the indexed chunks")
    p.add_argument("--model", default=config.EMBEDDING_MODEL, help="model name, or 'all' for every candidate")
    p.add_argument("--chunking", default="heading", choices=["heading", "fixed", "all"])
    _add_kb(p)
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("search", help="search mode: list matching note sections without generation")
    p.add_argument("query")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--method", default=config.RETRIEVAL_METHOD, choices=["hybrid", "vector", "keyword"])
    p.add_argument("--chunking", default="heading", choices=["heading", "fixed"])
    p.add_argument("--model", default=config.EMBEDDING_MODEL)
    _add_kb(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="explanation mode: a short answer with citations to the notes")
    p.add_argument("question")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--model", default=config.EMBEDDING_MODEL, help="embedding model")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("quiz", help="practice mode: answer a question, then get graded against the notes")
    p.add_argument("--topic", help="what to practice; without it, due or weak points come first")
    p.add_argument("--n", type=int, default=1, help="number of questions")
    p.add_argument("--model", default=config.EMBEDDING_MODEL, help="embedding model")
    p.set_defaults(func=cmd_quiz)

    sub.add_parser("progress", help="mastery, review dates, and weak points").set_defaults(func=cmd_progress)

    p = sub.add_parser("review", help="a review session: practice, re-explain misses, ask questions; 「結束」 ends it")
    p.add_argument("--model", default=config.EMBEDDING_MODEL, help="embedding model")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("web", help="the review session on a local web page (127.0.0.1 only)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--open", action="store_true", help="open it in the default browser")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("tutor", help="AI CUP tutor in the terminal: your idea, then the question; /more /new /stage /quit")
    p.add_argument("--stage", default="task", choices=tutor.STAGES)
    p.set_defaults(func=cmd_tutor)

    p = sub.add_parser("tutor-ask", help="one AI CUP tutor question, then --more N presses of More hints")
    p.add_argument("question")
    p.add_argument("--stage", default="task", choices=tutor.STAGES)
    p.add_argument("--idea", required=True, help="your own idea; required, as on the web page")
    p.add_argument("--more", type=int, default=0, help="press More hints this many times after the answer")
    p.set_defaults(func=cmd_tutor_ask)

    p = sub.add_parser("tutor-verify", help="recompute the hash chain of the tutor log")
    p.add_argument("--log", help="log file (default: AI_TA_TUTOR_LOG or data/logs/tutor/turns.jsonl)")
    p.set_defaults(func=cmd_tutor_verify)

    p = sub.add_parser("eval-tutor", help="run a question set (stage, idea, question) through the AI CUP tutor")
    p.add_argument("--set", required=True, help="JSONL question set")
    p.add_argument("--out", required=True, help="where to write the results (keep it under dev/eval/private/aicup/)")
    p.add_argument("--note", help="what this run changed, saved in the results' meta")
    p.set_defaults(func=cmd_eval_tutor)

    p = sub.add_parser("eval-retrieval", help="score retrieval against the gold sections of the eval set")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--chunkings", default="heading,fixed", help="comma-separated: heading, fixed")
    p.add_argument("--methods", default="keyword,vector,hybrid", help="comma-separated: keyword, vector, hybrid")
    p.add_argument("--models", default=config.EMBEDDING_MODEL,
                   help="comma-separated embedding models, or 'all' for the step-5 candidates (must be installed)")
    p.add_argument("--set-file", help="score a JSONL file with id, category, question, gold instead of the built-in sets")
    _add_kb(p)
    _add_eval_options(p)
    p.set_defaults(func=cmd_eval_retrieval)

    p = sub.add_parser("eval-explain", help="run the eval set through explanation mode and measure it")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--chunking", default="heading", choices=["heading", "fixed"])
    p.add_argument("--model", default=config.EMBEDDING_MODEL, help="embedding model")
    _add_eval_options(p)
    p.set_defaults(func=cmd_eval_explain)
    return parser


def _add_kb(p: argparse.ArgumentParser) -> None:
    p.add_argument("--kb", default="course", choices=config.KNOWLEDGE_BASES,
                   help="knowledge base: course notes (default) or the AI CUP docs")


def _add_eval_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--set", dest="sets", action="append", choices=list(evaluate.EVAL_SETS),
                   help="question set; repeat for several (default: every set)")
    p.add_argument("--split", default="dev", choices=evaluate.SPLITS, help="dev (default), test, or all")
    p.add_argument("--ids", help="comma-separated question ids, to rerun only the questions a change can affect")
    p.add_argument("--allow-test", action="store_true",
                   help="required for test or all: the test split waits for step 7 (decision 0006)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
