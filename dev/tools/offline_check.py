"""Offline acceptance check (docs/architecture.md section 7).

Runs every mode (search, explain, practice, progress, a review session), the AI CUP tutor (search --kb aicup,
tutor-ask --more 2) and starts the web page (the review tab and the AI CUP tab), while listing the network
sockets of Ollama and the AI TA every half second, and reports any connection to another machine.

PASS (decision 0008 §4): every step exits 0 and the AI TA's own processes make no outside connection.
Ollama connecting to the two hosts recorded in architecture §7 (ollama.com's update and model-list service,
GitHub's download servers) is listed as a warning: neither is on the inference path, and both can appear at
any time while online. Ollama connecting anywhere else is a FAIL. The strict test is the run with Wi-Fi off. The web step loads the page and every asset it links to; whether
the browser itself fetches anything else was checked in a browser (architecture.md section 7).
Practice answers go to a temporary learner folder, so the real practice history is untouched; tutor turns go
to dev/eval/private/aicup/runs/<time>-offline-turns.jsonl, never to the real tutor log.

Run it from the repo root, once with the network on and once with Wi-Fi turned off:

    ../.venv/bin/python dev/tools/offline_check.py

The report is printed and also saved to data/logs/offline-check-<time>.txt (not in Git).
Exit status 0 means every mode worked and no outside connection was seen.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCAL = re.compile(r"^(127\.0\.0\.1|\[::1\]|localhost|\*)(:|$)")
STEPS = [
    ("search", ["search", "資訊增益怎麼算？"], None),
    ("explain", ["ask", "決策樹的資訊增益為什麼會偏好值很多的特徵？"], None),
    ("practice", ["quiz", "--topic", "決策樹 資訊增益", "--n", "1"],
     "資訊增益是分割前的熵減去分割後的加權熵，選增益最大的特徵。\n"),
    ("progress", ["progress"], None),
    ("review", ["review"], "我想練決策樹\n資訊增益是分割前的熵減去分割後的加權熵，選增益最大的特徵。\n進度\n結束\n"),
    ("search aicup", ["search", "--kb", "aicup", "提交檔的格式是什麼？"], None),
    ("tutor-ask", ["tutor-ask", "--stage", "task", "--idea", "我覺得要先弄清楚分數怎麼算", "--more", "2",
                   "這個比賽的分數是怎麼算的？"], None),
]
TUTOR_TAB = "AI CUP 引導"
# Hosts Ollama is known to contact outside inference (architecture §7): a warning, not a failure.
KNOWN_OLLAMA_HOSTS = ("ollama.com", "www.ollama.com", "registry.ollama.ai", "github.com", "api.github.com",
                      "objects.githubusercontent.com", "release-assets.githubusercontent.com")
KNOWN_SUFFIXES = (".ollama.com", ".ollama.ai", ".github.com", ".githubusercontent.com", ".github.io")
ASSET = re.compile(r'(?:src|href)="(/[^"]+)"')
OUTSIDE = re.compile(r'(?:src|href)="(https?://[^"]+)"')


def network_reachable() -> bool:
    """Whether this machine can reach the internet at all (the test condition, not the AI TA)."""
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=2).close()
        return True
    except OSError:
        return False


def pids(pattern: str) -> set[str]:
    return set(subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split())


def ollama_pids() -> set[str]:
    return pids("Ollama.app|ollama serve|ollama runner")


def ai_ta_pids() -> set[str]:
    return pids("m ai_ta")   # matches "python -m ai_ta"; a leading "-" would be read as a pgrep option


def known_host_ips() -> set[str]:
    """Addresses the known Ollama hosts resolve to now (empty when offline)."""
    ips: set[str] = set()
    for host in KNOWN_OLLAMA_HOSTS:
        try:
            ips |= {info[4][0] for info in socket.getaddrinfo(host, 443)}
        except OSError:
            pass
    return ips


def host_name(address: str) -> str:
    ip = address.rsplit(":", 1)[0].strip("[]")
    try:
        return socket.gethostbyaddr(ip)[0]
    except OSError:
        return ""


def is_known(address: str, known_ips: set[str]) -> bool:
    ip = address.rsplit(":", 1)[0].strip("[]")
    name = host_name(address)
    return ip in known_ips or name in KNOWN_OLLAMA_HOSTS or name.endswith(KNOWN_SUFFIXES)


class Watcher(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.found: dict[tuple[str, str, str], int] = {}   # (owner, process, remote) -> samples
        self.samples = 0
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            ollama, ai_ta = ollama_pids(), ai_ta_pids()
            out = subprocess.run(["lsof", "-nP", "-i"], capture_output=True, text=True).stdout
            for line in out.splitlines()[1:]:
                cols = line.split()
                if len(cols) < 9 or cols[1] not in ollama | ai_ta:
                    continue
                name = " ".join(cols[8:])
                if "->" in name:
                    remote = name.split("->", 1)[1].split()[0]
                    if not LOCAL.match(remote):
                        key = ("ai_ta" if cols[1] in ai_ta else "ollama", cols[0], remote)
                        self.found[key] = self.found.get(key, 0) + 1
            self.samples += 1
            time.sleep(0.5)


def fetch(url: str) -> tuple[int, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy
    try:
        with opener.open(url, timeout=10) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as exc:
        return getattr(exc, "code", 0) or 0, ""


def call_api(base: str, api_name: str, data: list, timeout: float = 300) -> tuple[bool, str]:
    """Call a Gradio event the way the page does, with the standard library: POST, then read the event stream."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(f"{base}/gradio_api/call/{api_name}", data=json.dumps({"data": data}).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with opener.open(request, timeout=30) as response:
            event_id = json.loads(response.read())["event_id"]
        with opener.open(f"{base}/gradio_api/call/{api_name}/{event_id}", timeout=timeout) as response:
            stream = response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if "event: complete" not in stream:
        return False, stream[-300:]
    payload = stream.split("event: complete", 1)[1].split("data:", 1)[1].strip().splitlines()[0]
    try:   # Gradio escapes non-ASCII; decode so the reply text can be checked
        payload = json.dumps(json.loads(payload), ensure_ascii=False)
    except ValueError:
        pass
    return True, payload


def check_tutor_tab(base: str, report) -> bool:
    """The AI CUP tab: Gradio switches tabs in the browser, so check /config for it and send one question."""
    status, text = fetch(base + "/config")
    has_tab = status == 200 and TUTOR_TAB in text
    started = time.perf_counter()
    ok, payload = call_api(base, "tutor_ask", ["task", "我覺得要先看提交格式", "提交檔要用什麼格式？", []])
    answered = ok and "第 1 層" in payload
    report(f"== web tutor tab: /config {status}, tab {'found' if has_tab else 'MISSING'}; "
           f"tutor_ask {'answered' if answered else 'FAILED'} in {time.perf_counter() - started:.1f} s")
    if not answered:
        report("   " + payload[:300])
    return has_tab and answered


def check_web(env: dict[str, str], report) -> bool:
    """Start the web page, load it and the assets it links to, check the AI CUP tab, and stop it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    started = time.perf_counter()
    server = subprocess.Popen([sys.executable, "-m", "ai_ta", "web", "--port", str(port)], env=env, cwd=REPO,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        status, html = 0, ""
        while time.perf_counter() - started < 120 and status != 200:
            if server.poll() is not None:
                break
            time.sleep(1)
            status, html = fetch(base + "/")
        assets = sorted(set(ASSET.findall(html)))
        failed_assets = [a for a in assets if fetch(base + a)[0] != 200]
        outside = sorted(set(OUTSIDE.findall(html)))
        theme_status, theme = fetch(base + "/theme.css")
        google_fonts = "fonts.googleapis" in theme
        ok = status == 200 and theme_status == 200 and not failed_assets and not outside and not google_fonts
        report(f"== web: page {status}, {len(assets) - len(failed_assets)}/{len(assets)} assets, theme {theme_status}, "
               f"{time.perf_counter() - started:.1f} s")
        report(f"   outside links in the page: {', '.join(outside) or 'none'}; Google fonts in the theme: "
               f"{'yes' if google_fonts else 'no'}")
        if failed_assets:
            report("   failed assets: " + ", ".join(failed_assets[:5]))
        if status != 200 and server.poll() is not None:
            report("   stderr: " + (server.stderr.read() or "")[-400:])
        return ok and status == 200 and check_tutor_tab(base, report)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


def main() -> int:
    lines: list[str] = []

    def report(text: str = "") -> None:
        print(text)
        lines.append(text)

    report(f"offline check {datetime.now():%Y-%m-%d %H:%M}")
    report(f"internet reachable: {'yes' if network_reachable() else 'no (offline run)'}")
    tutor_log = REPO / "dev" / "eval" / "private" / "aicup" / "runs" / f"{datetime.now():%Y-%m-%d-%H%M}-offline-turns.jsonl"
    env = {**os.environ, "PYTHONPATH": str(REPO / "dev" / "src"), "COLUMNS": "160",
           "AI_TA_LEARNER_DIR": tempfile.mkdtemp(prefix="ai-ta-offline-"), "AI_TA_TUTOR_LOG": str(tutor_log)}
    report(f"tutor log for this run: {tutor_log.relative_to(REPO)}")
    known_ips = known_host_ips()
    watcher = Watcher()
    watcher.start()
    failed = []
    for label, args, stdin in STEPS:
        started = time.perf_counter()
        result = subprocess.run([sys.executable, "-m", "ai_ta", *args], input=stdin, capture_output=True,
                                text=True, env=env, cwd=REPO)
        report(f"== {label}: exit {result.returncode}, {time.perf_counter() - started:.1f} s")
        for line in (result.stdout.strip().splitlines() or ["(no output)"])[-4:]:
            report("   " + line[:150])
        if result.returncode:
            failed.append(label)
            report("   stderr: " + result.stderr.strip()[-400:])
    if not check_web(env, report):
        failed.append("web")
    watcher.stop.set()
    watcher.join()
    report(f"network samples: {watcher.samples}")
    blocking, warnings = [], []
    for (owner, process, remote), count in sorted(watcher.found.items()):
        line = f"   {owner} ({process}) -> {remote} {host_name(remote) or ''} (seen in {count} samples)"
        (warnings if owner == "ollama" and is_known(remote, known_ips) else blocking).append(line)
    report("outside connections by the AI TA or to unknown hosts: " + ("none" if not blocking else ""))
    for line in blocking:
        report(line)
    report("warnings (Ollama to known hosts, architecture §7): " + ("none" if not warnings else ""))
    for line in warnings:
        report(line)
    passed = not failed and not blocking
    report(f"result: {'PASS' if passed else 'FAIL'}"
           + (f" (failed: {', '.join(failed)})" if failed else "")
           + (f" ({len(warnings)} warnings)" if warnings else ""))
    out = REPO / "data" / "logs" / f"offline-check-{datetime.now():%Y-%m-%d-%H%M}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {out.relative_to(REPO)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
