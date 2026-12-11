"""The review session on a local web page (Gradio), built to work offline (decision 0007, architecture §7).

Network features are off: analytics and the version check (GRADIO_ANALYTICS_ENABLED, set before Gradio
is imported), public share links, server-side rendering, run history, and the footer. The default theme's
fonts and KaTeX ship inside the package. The server listens on 127.0.0.1 only and serves files only from
the folders the notes' slide links point to.
"""

from __future__ import annotations

import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from urllib.parse import quote  # noqa: E402

import gradio as gr  # noqa: E402

from . import config, index, review, tutor  # noqa: E402
from .ingest import PageLink  # noqa: E402
from .retrieve import Retriever  # noqa: E402
from .textutil import clean_text  # noqa: E402
from .tutorlog import TutorLog  # noqa: E402

LATEX = [{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]
QUICK = ("開始", "下一題", "提示", "放棄", "進度")
FONTS = ["Source Sans Pro", "PingFang TC", "Noto Sans TC", "system-ui", "sans-serif"]
CSS = ".status { font-size: 0.9em; }"
TUTOR_TAB = "AI CUP 引導"
NO_AICUP_INDEX = "還沒有 AI CUP 的索引。先執行 `python -m ai_ta index --kb aicup` 和 `python -m ai_ta embed --kb aicup`，再重新開啟網頁。"
SOURCE_PREVIEW_CHARS = 1500


def message_text(content) -> str:
    """The text of a chat message. Gradio 6 hands back [{'text': ..., 'type': 'text'}], not a plain string;
    turning that list into a string sent the wrapper to the session, so commands like 「放棄」 never matched."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, (list, tuple)):
        return "".join(message_text(part) for part in content if not isinstance(part, dict) or
                       part.get("type", "text") == "text")
    return ""


def page_url(link: PageLink) -> str:
    """Opens the slide PDF at the cited page in the browser's own viewer."""
    path = (config.VAULT_ROOT / link.pdf).resolve()
    return f"/gradio_api/file={quote(str(path))}#page={link.page}"


def slide_folders(retriever: Retriever) -> list[str]:
    return sorted({str((config.VAULT_ROOT / link.pdf).resolve().parent)
                   for chunk in retriever.chunks.values() for link in chunk.page_links})


def tier_status(tier: int) -> str:
    return f"**目前層級：第 {tier} 層**（{('方向', '具體提示', '短範例')[tier - 1]}）"


def sources_markdown(reply: tutor.TutorReply) -> str:
    """The cited passages in full, shown in the page. The AI CUP folder is not served (architecture §7), and
    the text sits in a code block so no link or image in it is rendered or fetched."""
    if not reply.passages:
        return "（沒有出處）"
    parts = []
    for n, chunk in enumerate(reply.passages, start=1):
        text = clean_text(chunk.text)[:SOURCE_PREVIEW_CHARS].replace("```", "ˋˋˋ")
        parts.append(f"**[{n}] {chunk.location}**  \n`{chunk.file}`\n\n```text\n{text}\n```")
    return "\n\n".join(parts)


def build(retriever: Retriever, events=None, *, tutor_retriever: Retriever | None = None,
          tutor_log: TutorLog | None = None, tutor_chat=None) -> gr.Blocks:
    sessions: dict[str, review.ReviewSession] = {}
    tutors: dict[str, tutor.TutorSession] = {}

    def tutor_for(request: gr.Request) -> tutor.TutorSession:
        key = (request.session_hash if request else None) or "local"
        if key not in tutors:
            tutors[key] = tutor.TutorSession(tutor_retriever, source="web", session_id=key,
                                             log=tutor_log or TutorLog(), chat=tutor_chat)
        return tutors[key]

    def tutor_ask(stage: str, idea: str, question: str, history: list, request: gr.Request):
        session = tutor_for(request)
        session.set_stage(stage)
        history = list(history or [])
        if not (idea or "").strip():
            return (history + [{"role": "assistant", "content": tutor.IDEA_REQUIRED}], idea, question,
                    tier_status(session.tier), gr.update(), gr.update())
        if not (question or "").strip():
            return (history + [{"role": "assistant", "content": "請輸入問題。"}], idea, question,
                    tier_status(session.tier), gr.update(), gr.update())
        reply = session.ask(idea, question)
        history += [{"role": "user", "content": f"**我的想法**：{idea.strip()}\n\n**問題**：{question.strip()}"},
                    {"role": "assistant", "content": f"（第 {reply.tier} 層）\n\n{reply.text}"}]
        return (history, "", "", tier_status(session.tier), sources_markdown(reply),
                gr.update(interactive=session.tier < tutor.MAX_TIER))

    def tutor_more(history: list, request: gr.Request):
        session = tutor_for(request)
        reply = session.more()
        history = list(history or []) + [{"role": "user", "content": "More hints"}]
        prefix = f"（第 {reply.tier} 層）\n\n" if reply.called_model else ""
        history.append({"role": "assistant", "content": prefix + reply.text})
        return (history, tier_status(session.tier), sources_markdown(reply) if reply.called_model else gr.update(),
                gr.update(interactive=session.tier < tutor.MAX_TIER))

    def tutor_new(request: gr.Request):
        session = tutor_for(request)
        notice = session.new_question()
        return ([{"role": "assistant", "content": notice}], tier_status(session.tier), "",
                gr.update(interactive=True))

    def tutor_stage(stage: str, request: gr.Request):
        tutor_for(request).set_stage(stage)

    def session_for(request: gr.Request) -> review.ReviewSession:
        key = request.session_hash or "local"
        if key not in sessions:
            kwargs = {"events": events} if events else {}
            sessions[key] = review.ReviewSession(retriever, link=page_url, **kwargs)
        return sessions[key]

    def start(request: gr.Request):
        session = session_for(request)
        return [{"role": "assistant", "content": session.opening().markdown}], session.status()

    def add_message(text: str, history: list):
        if not text.strip():
            return "", history
        return "", history + [{"role": "user", "content": text.strip()}]

    def respond(history: list, request: gr.Request):
        session = session_for(request)
        last = history[-1] if history else None
        if not last or last["role"] != "user":
            return history, session.status()
        replies = session.handle(message_text(last["content"]))
        history = history + [{"role": "assistant", "content": reply.markdown} for reply in replies]
        return history, session.status()

    with gr.Blocks(title="AI TA 複習") as demo:
        with gr.Tab("複習"):
            with gr.Row():
                with gr.Column(scale=4):
                    chat = gr.Chatbot(latex_delimiters=LATEX, height=620, label="複習", group_consecutive_messages=False)
                    with gr.Row():
                        box = gr.Textbox(placeholder="作答、提問，或說想練的主題（例如「我想練決策樹」）", show_label=False,
                                         scale=6, autofocus=True)
                        send = gr.Button("送出", variant="primary", scale=1)
                    with gr.Row():
                        quick = [gr.Button(name, size="sm") for name in QUICK]
                with gr.Column(scale=1):
                    status = gr.Markdown(elem_classes="status")

            demo.load(start, outputs=[chat, status])
            for trigger in (box.submit, send.click):
                trigger(add_message, [box, chat], [box, chat], queue=False).then(respond, chat, [chat, status])
            for button, name in zip(quick, QUICK):
                button.click(lambda history, name=name: history + [{"role": "user", "content": name}], chat, chat,
                             queue=False).then(respond, chat, [chat, status])

        with gr.Tab(TUTOR_TAB):
            if tutor_retriever is None:
                gr.Markdown(NO_AICUP_INDEX)
            else:
                with gr.Row():
                    stage = gr.Dropdown([(tutor.STAGE_NAMES[k], k) for k in tutor.STAGES], value="task", label="階段",
                                        scale=1)
                    tier = gr.Markdown(tier_status(1), elem_classes="status")
                tchat = gr.Chatbot(height=460, label=TUTOR_TAB, group_consecutive_messages=False, latex_delimiters=LATEX)
                idea = gr.Textbox(label="我的想法（必填）", placeholder="先寫你自己的想法：你覺得是什麼、打算怎麼做、卡在哪裡", lines=2)
                question = gr.Textbox(label="問題", placeholder="你想問的問題", lines=2)
                with gr.Row():
                    ask = gr.Button("送出", variant="primary", interactive=False)
                    more = gr.Button("More hints")
                    new = gr.Button("New question")
                with gr.Accordion("出處原文", open=False):
                    sources = gr.Markdown("（還沒有出處）")
                # The send button stays off until the idea is filled in; tutor_ask checks again on the server.
                idea.change(lambda text: gr.update(interactive=bool((text or "").strip())), idea, ask, queue=False)
                ask.click(tutor_ask, [stage, idea, question, tchat], [tchat, idea, question, tier, sources, more],
                          api_name="tutor_ask")
                more.click(tutor_more, tchat, [tchat, tier, sources, more], api_name="tutor_more")
                new.click(tutor_new, None, [tchat, tier, sources, more], api_name="tutor_new")
                stage.change(tutor_stage, stage, None, queue=False)
    # One request at a time: the session and the index are shared, and a double click waits its turn.
    demo.queue(default_concurrency_limit=1)
    return demo


def launch(port: int = 7860, open_browser: bool = False) -> None:
    conn = index.connect(check_same_thread=False)
    retriever = Retriever(conn)
    retriever._vectors()   # load the vectors now, so requests never read the index file
    tutor_retriever = None
    if config.index_path("aicup").exists():   # never create an empty AI CUP index just by opening the page
        tutor_retriever = Retriever(index.connect(config.index_path("aicup"), check_same_thread=False), kb="aicup")
        tutor_retriever._vectors()
    demo = build(retriever, tutor_retriever=tutor_retriever)
    demo.launch(server_name="127.0.0.1", server_port=port, share=False, ssr_mode=False, inbrowser=open_browser,
                allowed_paths=slide_folders(retriever), footer_links=[], run_history=False,
                theme=gr.themes.Default(font=FONTS), css=CSS)
