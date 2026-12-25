"""화면용 로컬 서버. 127.0.0.1에서만 열리고(외부 접속 불가), 화면(web/index.html)과 엔진을 잇는다.

화면은 Edge '앱 창'(주소창 없는 창)으로 띄운다. 창이 닫혀 신호(ping)가 끊기면 서버도 스스로 끝난다.
"""
from __future__ import annotations

import configparser
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__
from .reader import ENCODINGS, DecodeError, normalize_for_analysis
from .report import render, write_json, write_atomic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # app 폴더
HOME = os.path.dirname(ROOT) if os.path.basename(ROOT).lower() == "app" else ROOT
WEB = os.path.join(ROOT, "web")
INI = os.path.join(HOME, "YamoonAIDetector.ini")
_OLD_INI = os.path.join(HOME, "YamoonAIReader.ini")   # 이전 이름 — 있으면 한 번 옮긴다
if not os.path.exists(INI) and os.path.exists(_OLD_INI):
    try:
        os.replace(_OLD_INI, INI)
    except OSError:
        pass
LOG = os.path.join(HOME, "오류기록.txt")
UPLOAD = tempfile.mkdtemp(prefix="YamoonAIDetector_upload_")


LATEST_URL = "https://github.com/Yamoon-jjang/Yamoon-AI-Detector/releases/latest"


def read_build() -> dict | None:
    """배포본에만 들어 있는 빌드 번호·만든 때·소스 표시(build.json). 없으면 시험본."""
    try:
        with open(os.path.join(ROOT, "build.json"), encoding="utf-8") as f:
            d = json.load(f)
        return {"no": int(d["no"]), "utc": int(d["utc"]), "sha": str(d["sha"])[:8]}
    except (OSError, ValueError, KeyError, TypeError):
        return None


BUILD = read_build()


def log_error(text: str):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + text + "\n")
    except Exception:
        pass


MIN_PASTE_CHARS = 500
WINDOW_TIMEOUT = 180      # 초


REPORT_SUFFIX = (".판독.html", ".판독.json")
CSV_PREFIX = "판독목록_"


def report_files(out: str) -> list:
    """결과 폴더 바로 아래에서 판독기가 만든 보고서(*.판독.html / *.판독.json)만 돌려준다."""
    try:
        names = os.listdir(out)
    except OSError:
        return []
    return [os.path.join(out, n) for n in names
            if (n.endswith(REPORT_SUFFIX) or (n.startswith(CSV_PREFIX) and n.endswith(".csv")))
            and os.path.isfile(os.path.join(out, n))]


def report_stem(out: str, name: str, sha1: str) -> str:
    """보고서 이름(확장자 앞부분). 내용이 다른 글의 보고서가 이미 있으면 '이름 (2)'처럼 피해서 덮어쓰지 않는다.
    같은 글을 다시 판독하면 같은 이름을 쓴다(보고서 JSON 앞부분의 sha1로 구별)."""
    base = stem = os.path.splitext(name)[0]
    k = 2
    while True:
        js, ht = (os.path.join(out, stem + x) for x in (".판독.json", ".판독.html"))
        if not os.path.exists(js) and not os.path.exists(ht):
            return stem
        try:
            with open(js, encoding="utf-8") as f:
                if f'"sha1":"{sha1}"' in f.read(4096):
                    return stem
        except (OSError, UnicodeDecodeError):
            pass
        stem = f"{base} ({k})"
        k += 1


def save_report(j: dict, res: dict, original: str, out: str):
    """HTML·JSON 보고서를 저장하고 HTML 경로를 돌려준다."""
    os.makedirs(out, exist_ok=True)
    stem = report_stem(out, j["name"], res["sha1"])
    write_json(res, os.path.join(out, stem + ".판독.json"))
    path = os.path.join(out, stem + ".판독.html")
    write_atomic(path, render(res, original))
    return path


def unique_name(name: str) -> str:
    """목록에 같은 이름이 있으면 '이름 (2).txt'처럼 붙인다(보고서 파일이 서로 덮어쓰지 않도록)."""
    used = {os.path.splitext(j["name"])[0].casefold() for j in S.jobs.values()}
    if os.path.splitext(name)[0].casefold() not in used:
        return name
    stem, ext = os.path.splitext(name)
    k = 2
    while f"{stem} ({k})".casefold() in used:
        k += 1
    return f"{stem} ({k}){ext}"


def find_dup(sha: str):
    """내용이 같은 파일이 이미 목록에 있으면 그 작업을 돌려준다."""
    return next((j for j in S.jobs.values() if j.get("sha") == sha), None)


def paste_name(text: str) -> str:
    """붙여 넣은 글의 이름: 첫 줄 앞부분(없으면 '붙여넣은 글 N')."""
    line = next((x.strip() for x in text.splitlines() if x.strip()), "")
    line = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", line)
    line = re.sub(r"\s+", " ", line).strip(" .")
    if len(line) > 24:
        line = line[:24].rstrip() + "…"
    if not line:
        n = sum(1 for j in S.jobs.values() if j["name"].startswith("붙여넣은 글")) + 1
        line = f"붙여넣은 글 {n}"
    return line + ".txt"


CSV_COLS = ("파일", "판정", "AI 문체 의심도", "AI 의심 구간 비중(%)", "흔적 근거(%)", "문체만(%)", "판정 불가(%)",
            "번역문 그대로 의심도", "글자 수", "회차", "문장", "의심 문장", "흔적 표현", "1000자당 흔적", "사람 신호",
            "챗봇 잔재", "민감도", "번역 소설", "판독 시간(초)", "판독 시각", "정밀 검토 구간 비중(%)", "판독 모델")


def csv_row(j: dict) -> list:
    r = j["result"]
    s, st = r["summary"], r["stats"]
    o = j.get("opt") or {}
    pct = lambda x: "" if x is None else round(x * 100, 1)
    index = lambda x: "" if x is None else x*100
    return [j["name"], s.get("verdict_ko", ""), index(s.get("ai_rate")), pct(s.get("share_suspect")),
            pct(s.get("rate_evidence")), pct(s.get("rate_style")), pct(s.get("share_unknown")),
            index(s.get("alt_rate")), st.get("chars"), st.get("chapters"), st.get("sentences"),
            st.get("suspicious_sentences"), st.get("trace_hits"), st.get("trace_per_k"), st.get("human_signals"),
            "있음" if s.get("direct_evidence") else "", {"strict": "엄격", "normal": "보통", "lenient": "관대"}.get(
                o.get("sensitivity"), ""), "켬" if o.get("translation") else "끔", st.get("seconds"),
            time.strftime("%Y-%m-%d %H:%M", time.localtime(j.get("finished") or time.time())), pct(s.get("share_review")), s.get("score_model", "legacy")]


def safe_name(name: str) -> str:
    name = os.path.basename(name.replace("\\", "/"))
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).rstrip(" .") or "글.txt"
    if re.match(r"(?i)^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", name):
        name = "_" + name
    return name


class State:
    def __init__(self):
        self.cfg = configparser.ConfigParser(interpolation=None)   # 폴더 이름의 %를 그대로 저장
        self.cfg.read(INI, encoding="utf-8")
        if "설정" not in self.cfg:
            self.cfg["설정"] = {}
        self.jobs: dict[str, dict] = {}          # id → 작업 정보(파일 하나)
        self.order: list[str] = []
        self.lock = threading.Lock()
        self.queue: list[str] = []
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.last_ping = time.time()
        self.engine_ready = False
        self.analyzer_lock = threading.Lock()
        self.analyzers: dict[str, Analyzer] = {}
        self.eval_state: dict = {"state": "idle"}

    # 설정
    def get(self, key, default):
        return self.cfg["설정"].get(key, default)

    def settings(self) -> dict:
        return {"sensitivity": self.get("민감도", "normal"),
                "translation": self.get("번역소설", "false") == "true",
                "out_dir": self.get("결과폴더", os.path.join(HOME, "판독결과")),
                "theme": self.get("테마", "light")}

    def save_settings(self, d: dict):
        c = self.cfg["설정"]
        if "sensitivity" in d and d["sensitivity"] in ("strict", "normal", "lenient"):
            c["민감도"] = d["sensitivity"]
        if "translation" in d:
            c["번역소설"] = "true" if d["translation"] else "false"
        if d.get("out_dir"):
            c["결과폴더"] = d["out_dir"]
        if d.get("theme") in THEMES:
            c["테마"] = d["theme"]
        try:
            with open(INI, "w", encoding="utf-8") as f:
                self.cfg.write(f)
        except Exception:
            log_error(traceback.format_exc())

    def analyzer(self, sens: str, trans: bool) -> Analyzer:
        key = f"{sens}|{trans}"
        with self.analyzer_lock:
            if key not in self.analyzers:
                from .pipeline import Analyzer, Options
                self.analyzers[key] = Analyzer(Options(sensitivity=sens, translation_mode=trans))
            return self.analyzers[key]


S = State()


def warm_up():
    try:
        from .nlp import warm_up as w
        w()
        S.analyzer("normal", False)
        from .fiction_review import load_model
        load_model()
    except Exception:
        log_error(traceback.format_exc())
    S.engine_ready = True


def job_public(j: dict) -> dict:
    keys = ("id", "name", "state", "progress", "stage", "cur", "total", "chars", "prob", "verdict",
            "verdict_ko", "direct", "seconds", "opt", "error", "size", "snip", "started", "finished", "source", "encoding", "encoding_override", "save_error")
    return {k: j.get(k) for k in keys}


THEMES = ("light", "paper", "slate", "dark", "contrast")


class Stopped(Exception):
    """사용자가 [판독 중지]를 눌렀을 때 진행 중인 판독을 멈추는 신호."""


def run_queue():
    while True:
        with S.lock:
            if not S.queue or S.stop_flag.is_set():
                S.queue.clear()
                S.stop_flag.clear()
                S.worker = None
                return
            jid = S.queue.pop(0)
        j = S.jobs.get(jid)
        if not j:
            continue
        st = S.settings()
        j.update(state="running", progress=0.0, error=None, snip="", started=time.time())
        try:
            an = S.analyzer(st["sensitivity"], st["translation"])

            def prog(x, stage="", cur=0, total=0, snip="", j=j):
                if S.stop_flag.is_set():
                    raise Stopped()
                j.update(progress=x, stage=stage or j.get("stage"), cur=cur, total=total)
                if snip:
                    j["snip"] = snip
            res, doc = an.analyze_file(j["path"], progress=prog, encoding=j.get("encoding_override", "auto"))
            rp = save_error = None
            try:
                rp = save_report(j, res, doc.original, st["out_dir"])
            except OSError as e:         # 저장만 실패한 것이므로 판독 결과는 화면에 그대로 보여 준다
                log_error(f"[{j.get('name')}] 보고서 저장 실패\n{traceback.format_exc()}")
                save_error = f"보고서를 저장하지 못했습니다({e.strerror or e}). 결과 폴더를 확인하거나 바꾼 뒤 [보고서 열기]를 누르면 다시 저장합니다."
            res.pop("sentences", None)       # 화면에서 쓰지 않는 문장별 점수는 메모리에서 내린다
            s = res["summary"]
            j.update(state="done", progress=1.0, result=res, original=doc.original, report=rp, save_error=save_error,
                     encoding=doc.encoding, chars=res["stats"]["chars"], prob=s.get("ai_rate"), verdict=s["verdict"],
                     verdict_ko=s["verdict_ko"], direct=s["direct_evidence"],
                     seconds=res["stats"]["seconds"],
                     finished=time.time(),
                     opt={"sensitivity": st["sensitivity"], "translation": st["translation"]})
        except DecodeError as e:
            j.update(state="error", error=str(e), encoding=None)
        except Stopped:
            j.update(state="stopped", progress=0.0, stage=None, cur=None, total=None, snip="")
        except Exception:
            tb = traceback.format_exc()
            log_error(f"[{j.get('name')}]\n{tb}")
            j.update(state="error", error=tb.strip().splitlines()[-1])


def start_worker():
    with S.lock:
        if S.worker and S.worker.is_alive():
            return
        S.worker = threading.Thread(target=run_queue, daemon=True)
        S.worker.start()


def run_eval(files: list[tuple[str, int]], sens: str, trans: bool):
    """정확도 시험: 실제 화면과 같은 판정(AI·혼합·사람·판정 불가)과 같은 수치(AI 문체 의심도)로 잰다.
    - 오판: 사람 글이 'AI' 또는 '혼합'으로 판정된 경우
    - 탐지: AI 글이 'AI' 또는 '혼합'으로 판정된 경우
    - 판정 불가는 빼지 않고 따로 센다."""
    from .cli import _auroc, _tpr_at_fpr
    try:
        an = S.analyzer(sens, trans)
        rows = []
        for i, (path, lab) in enumerate(files, 1):
            S.eval_state.update(progress=(i - 1) / len(files), current=os.path.basename(path))
            try:
                res, _ = an.analyze_file(path)
            except DecodeError as e:
                rows.append({"name": os.path.basename(path).split("__")[-1], "label": lab, "prob": None,
                             "verdict": "decode_error", "verdict_ko": "읽기 오류", "error": str(e)})
                continue
            except Exception as e:       # 파일 하나의 문제로 시험 전체가 멈추지 않게 한다
                log_error(f"[정확도 시험: {os.path.basename(path)}]\n{traceback.format_exc()}")
                rows.append({"name": os.path.basename(path).split("__")[-1], "label": lab, "prob": None,
                             "verdict": "decode_error", "verdict_ko": "읽기 오류", "error": f"{type(e).__name__}: {e}"})
                continue
            sm = res["summary"]
            rate = sm.get("ai_rate")
            rows.append({"name": os.path.basename(path).split("__")[-1], "label": lab, "prob": rate,
                         "verdict": sm["verdict"], "verdict_ko": sm["verdict_ko"]})
        flagged = lambda r: r["verdict"] in ("ai", "mixed")
        by = {k: [r for r in rows if r["label"] == k] for k in (0, 1, 2)}
        count = lambda rs: {v: sum(1 for r in rs if r["verdict"] == v) for v in ("ai", "mixed", "human", "uncertain", "unknown", "not_korean", "decode_error")}
        judged0 = [r for r in by[0] if r["verdict"] not in ("unknown", "not_korean", "decode_error")]
        judged1 = [r for r in by[1] if r["verdict"] not in ("unknown", "not_korean", "decode_error")]
        judged2 = [r for r in by[2] if r["verdict"] not in ("unknown", "not_korean", "decode_error")]
        y = [0] * len(judged0) + [1] * len(judged1)
        p = [r["prob"] or 0.0 for r in judged0 + judged1]
        t1, _ = _tpr_at_fpr(y, p, 0.01)
        au = _auroc(y, p)
        S.eval_state.update(state="done", progress=1.0, result={
            "human": len(by[0]), "ai": len(by[1]), "mixed_docs": len(by[2]),
            "counts": {"human": count(by[0]), "ai": count(by[1]), "mixed": count(by[2])},
            "fpr": sum(map(flagged, judged0)) / len(judged0) if judged0 else None,
            "fpr_ai": sum(1 for r in judged0 if r["verdict"] == "ai") / len(judged0) if judged0 else None,
            "tpr": sum(map(flagged, judged1)) / len(judged1) if judged1 else None,
            "mixed_found": sum(map(flagged, judged2)) / len(judged2) if judged2 else None,
            "uncertain": sum(1 for r in rows if r["verdict"] == "uncertain"),
            "unknown": sum(1 for r in rows if r["verdict"] in ("unknown", "not_korean")),
            "decode_errors": sum(1 for r in rows if r["verdict"] == "decode_error"),
            "judged_human": len(judged0),
            "coverage": {name: len(js) / len(by[k]) if by[k] else None
                         for k, name, js in ((0, "human", judged0), (1, "ai", judged1), (2, "mixed", judged2))},
            "auroc": None if au != au else au, "tpr_at_1": None if t1 != t1 else t1,
            "wrong": [r for r in rows if (r["label"] == 0 and flagged(r)) or r["verdict"] in ("uncertain", "unknown", "not_korean", "decode_error") or
                      (r["label"] in (1, 2) and not flagged(r))],
            "rows": rows})
    except Exception:
        tb = traceback.format_exc()
        log_error(tb)
        S.eval_state.update(state="error", error=tb.strip().splitlines()[-1])


def choose_folder(initial: str) -> str | None:
    """Windows 폴더 선택 창(tkinter). 화면(브라우저)에서는 폴더 경로를 얻을 수 없어 서버가 띄운다."""
    result = {}

    def ask():
        try:
            import tkinter as tk
            from tkinter import filedialog
            r = tk.Tk()
            r.withdraw()
            r.attributes("-topmost", True)
            result["d"] = filedialog.askdirectory(title="결과 폴더 선택", initialdir=initial)
            r.destroy()
        except Exception:
            log_error(traceback.format_exc())
    t = threading.Thread(target=ask)
    t.start()
    t.join()
    d = result.get("d")
    return os.path.normpath(d) if d else None


def open_in_os(path: str):
    if sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606
    else:
        import webbrowser
        webbrowser.open("file://" + path)


class Handler(BaseHTTPRequestHandler):
    server_version = "YamoonAIDetector/" + __version__

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _raw_json(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype):
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _allowed(self) -> bool:
        # 다른 사이트에서 이 서버를 부르지 못하게: 같은 주소에서 온 요청만
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        return origin is None or origin.endswith("//" + host)

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        S.last_ping = time.time()
        try:
            if p in ("/", "/index.html"):
                return self._file(os.path.join(WEB, "index.html"), "text/html; charset=utf-8")
            if p == "/themes.css":
                return self._file(os.path.join(WEB, "themes.css"), "text/css; charset=utf-8")
            if p == "/app.svg":
                return self._file(os.path.join(WEB, "app.svg"), "image/svg+xml")
            if p == "/api/state":
                return self._json({"version": __version__, "build": BUILD, "ready": S.engine_ready, "settings": S.settings(),
                                   "running": bool(S.worker and S.worker.is_alive()),
                                   "jobs": [job_public(S.jobs[i]) for i in S.order if i in S.jobs],
                                   "eval": {k: v for k, v in S.eval_state.items() if k not in ("result", "files")},
                                   "calibrated": False})
            m = re.match(r"^/api/result/([\w-]+)$", p)
            if m:
                j = S.jobs.get(m.group(1))
                if not j or j.get("state") != "done":
                    return self._json({"error": "없음"}, 404)
                # 응답은 그때그때 만든다(큰 소설에서 같은 내용을 메모리에 두 벌 두지 않도록)
                body = json.dumps({"result": j["result"], "original": j["original"]},
                                  ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                return self._raw_json(body)
            m = re.match(r"^/api/report/([\w-]+)$", p)
            if m:
                j = S.jobs.get(m.group(1))
                if j and j.get("report") and os.path.exists(j["report"]):
                    return self._file(j["report"], "text/html; charset=utf-8")
                return self._json({"error": "없음"}, 404)
            if p == "/api/eval":
                return self._json(S.eval_state)
            return self._json({"error": "없는 주소"}, 404)
        except Exception:
            log_error(traceback.format_exc())
            return self._json({"error": "서버 오류"}, 500)

    def do_POST(self):
        if not self._allowed():
            return self._json({"error": "허용되지 않음"}, 403)
        u = urlparse(self.path)
        p = u.path
        S.last_ping = time.time()
        try:
            if p == "/api/ping":
                return self._json({"ok": True})
            if p == "/api/upload":
                # 본문 = 파일 내용 그대로. 이름은 ?name= (경로 없이 이름만 사용)
                q = parse_qs(u.query)
                name = safe_name(q.get("name", ["글.txt"])[0])
                data = self._body()
                sha = hashlib.sha1(data).hexdigest()
                with S.lock:
                    dup = find_dup(sha)
                    if dup:
                        return self._json({"dup": True, "id": dup["id"], "name": dup["name"]})
                    name = unique_name(name)
                jid = uuid.uuid4().hex[:12]
                d = os.path.join(UPLOAD, jid)
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, name)
                with open(path, "wb") as f:
                    f.write(data)
                S.jobs[jid] = {"id": jid, "name": name, "path": path, "state": "waiting", "progress": 0.0,
                               "size": len(data), "sha": sha, "source": "file", "encoding_override": "auto"}
                S.order.append(jid)
                return self._json({"id": jid})
            if p == "/api/paste":
                d = json.loads(self._body() or b"{}")
                text = d.get("text", "")
                if not isinstance(text, str):
                    return self._json({"error": "글을 입력해 주세요."}, 400)
                # 실제 분석용 사본과 같은 규칙으로 셈 (공백·제로폭·소개/요약 제외).
                from .segment import prepare_spans
                normalized, _, _ = normalize_for_analysis(text)
                _, ranges = prepare_spans(normalized)
                chars = sum(len(re.sub(r"\s", "", normalized[a:b])) for a, b in ranges)
                total = len(re.sub(r"\s", "", normalized))
                if not chars and total:
                    return self._json({"error": "작품 소개·간략 요약을 제외하면 판독할 본문이 없습니다. 소설 본문을 붙여 넣으세요."}, 400)
                if chars < MIN_PASTE_CHARS:
                    return self._json({"error": f"붙여넣기는 본문 {MIN_PASTE_CHARS}자 이상이 필요합니다. 현재 {chars:,}자 (공백·소개/요약 제외)."}, 400)
                sha = hashlib.sha1(text.encode("utf-8")).hexdigest()
                with S.lock:
                    dup = find_dup(sha)
                    if dup:
                        return self._json({"dup": True, "id": dup["id"], "name": dup["name"]})
                    name = unique_name(safe_name(paste_name(text)))
                jid = uuid.uuid4().hex[:12]
                dd = os.path.join(UPLOAD, jid)
                os.makedirs(dd, exist_ok=True)
                path = os.path.join(dd, name)
                with open(path, "wb") as f:
                    f.write(text.encode("utf-8"))
                S.jobs[jid] = {"id": jid, "name": name, "path": path, "state": "waiting", "progress": 0.0,
                               "size": len(text.encode("utf-8")), "sha": sha, "source": "paste", "encoding_override": "utf-8"}
                S.order.append(jid)
                return self._json({"id": jid, "name": name})
            if p == "/api/encoding":
                d = json.loads(self._body() or b"{}")
                enc = d.get("encoding")
                with S.lock:
                    j = S.jobs.get(d.get("id"))
                    if not j or j.get("source") != "file" or not j["name"].lower().endswith(".txt"):
                        return self._json({"error": "TXT 파일만 인코딩을 지정할 수 있습니다."}, 400)
                    if S.worker and S.worker.is_alive():
                        return self._json({"error": "판독 중에는 변경할 수 없습니다."}, 409)
                    if enc not in ENCODINGS:
                        return self._json({"error": "지원하지 않는 인코딩입니다."}, 400)
                    if enc != j.get("encoding_override", "auto"):
                        for k in ("result", "original", "report", "chars", "prob", "verdict", "verdict_ko",
                                  "direct", "seconds", "opt", "finished", "started", "encoding", "error",
                                  "stage", "cur", "total", "snip", "save_error"):
                            j.pop(k, None)
                        j.update(encoding_override=enc, state="waiting", progress=0.0)
                return self._json({"ok": True})
            if p == "/api/run":
                d = json.loads(self._body() or b"{}")
                ids = d.get("ids") or [i for i in S.order if S.jobs[i]["state"] != "done"
                                       or S.jobs[i].get("opt") != {"sensitivity": S.settings()["sensitivity"],
                                                                   "translation": S.settings()["translation"]}]
                if not ids:
                    ids = list(S.order)
                first = d.get("first")
                if first in ids:
                    # 사용자가 고른 파일을 맨 먼저 판독한다(이미 같은 설정으로 끝난 파일은 다시 하지 않음)
                    ids.remove(first)
                    ids.insert(0, first)
                with S.lock:
                    for i in ids:
                        if i in S.jobs and i not in S.queue:
                            S.jobs[i].update(state="waiting", progress=0.0)
                            S.queue.append(i)
                start_worker()
                return self._json({"queued": len(ids), "ids": ids})
            if p == "/api/open-manual":
                # 사용설명서(실행 폴더의 사용설명서.html)를 평소 쓰는 브라우저로 연다
                for cand in (os.path.join(HOME, "사용설명서.html"), os.path.join(ROOT, "web", "manual.html")):
                    if os.path.exists(cand):
                        open_in_os(cand)
                        return self._json({"ok": True})
                return self._json({"error": "사용설명서 파일이 없습니다"}, 404)
            if p == "/api/open-latest":
                import webbrowser
                webbrowser.open(LATEST_URL)
                return self._json({"ok": True})
            if p == "/api/stop":
                with S.lock:
                    if S.worker and S.worker.is_alive():
                        S.stop_flag.set()          # 진행 중인 판독은 다음 진행 보고 때 멈춘다
                    for i in S.queue:
                        S.jobs[i]["state"] = "stopped"
                    S.queue.clear()
                return self._json({"ok": True})
            if p == "/api/remove":
                d = json.loads(self._body() or b"{}")
                for i in d.get("ids", []):
                    if i in S.jobs and S.jobs[i]["state"] != "running":
                        shutil.rmtree(os.path.dirname(S.jobs[i]["path"]), ignore_errors=True)
                        S.jobs.pop(i, None)
                        S.order.remove(i)
                return self._json({"ok": True})
            if p == "/api/settings":
                S.save_settings(json.loads(self._body() or b"{}"))
                return self._json(S.settings())
            if p == "/api/choose-out":
                d = choose_folder(S.settings()["out_dir"])
                if d:
                    S.save_settings({"out_dir": d})
                return self._json(S.settings())
            if p == "/api/open-out":
                out = S.settings()["out_dir"]
                try:
                    os.makedirs(out, exist_ok=True)
                    open_in_os(out)
                except OSError:
                    log_error(traceback.format_exc())
                    return self._json({"error": "결과 폴더를 열 수 없습니다. [옵션]에서 결과 폴더를 바꿔 주세요."}, 500)
                return self._json({"ok": True})
            if p == "/api/open-report":
                j = S.jobs.get(json.loads(self._body() or b"{}").get("id"))
                if j and j.get("result"):
                    if not j.get("report") or not os.path.exists(j["report"]):
                        # 저장에 실패했거나 결과 내역을 비운 뒤라면 메모리의 결과로 보고서를 다시 만든다
                        try:
                            j["report"] = save_report(j, j["result"], j["original"], S.settings()["out_dir"])
                            j["save_error"] = None
                        except OSError as e:
                            log_error(traceback.format_exc())
                            return self._json({"error": f"보고서를 저장하지 못했습니다({e.strerror or e}). [옵션]에서 결과 폴더를 바꿔 주세요."}, 500)
                    open_in_os(j["report"])
                return self._json({"ok": True})
            if p == "/api/export-csv":
                # 판독한 글 목록을 표(CSV)로 저장하고 연다. 엑셀에서 한글이 깨지지 않게 BOM을 붙인다.
                done = [S.jobs[i] for i in S.order if S.jobs[i]["state"] == "done" and S.jobs[i].get("result")]
                if not done:
                    return self._json({"error": "판독한 글이 없습니다"}, 400)
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\r\n")  # 엑셀용 줄바꿈 명시
                w.writerow(CSV_COLS)
                for j in done:
                    w.writerow(csv_row(j))
                out = S.settings()["out_dir"]
                path = os.path.join(out, CSV_PREFIX + time.strftime("%Y%m%d-%H%M%S") + ".csv")
                try:
                    os.makedirs(out, exist_ok=True)
                    write_atomic(path, "\ufeff" + buf.getvalue())
                except OSError as e:
                    log_error(traceback.format_exc())
                    return self._json({"error": f"표를 저장하지 못했습니다({e.strerror or e}). [옵션]에서 결과 폴더를 바꿔 주세요."}, 500)
                open_in_os(path)
                return self._json({"path": path, "rows": len(done)})
            if p == "/api/out-stats":
                fs = report_files(S.settings()["out_dir"])
                size = 0
                for f in fs:
                    try:
                        size += os.path.getsize(f)
                    except OSError:
                        pass
                return self._json({"files": len(fs), "bytes": size, "out_dir": S.settings()["out_dir"]})
            if p == "/api/clear-out":
                # 판독기가 만든 보고서 파일만 지운다(결과 폴더 안의 다른 파일·폴더는 건드리지 않음)
                d = json.loads(self._body() or b"{}")
                if S.worker and S.worker.is_alive():
                    return self._json({"error": "판독 중에는 비울 수 없습니다"}, 409)
                n = fail = 0
                for f in report_files(S.settings()["out_dir"]):
                    try:
                        os.remove(f)
                        n += 1
                    except OSError:
                        fail += 1
                if d.get("list"):
                    with S.lock:
                        for i in [i for i in S.order if S.jobs[i]["state"] in ("done", "error", "stopped")]:
                            shutil.rmtree(os.path.dirname(S.jobs[i]["path"]), ignore_errors=True)
                            S.jobs.pop(i, None)
                            S.order.remove(i)
                return self._json({"removed": n, "failed": fail})
            if p == "/api/eval-upload":
                # 정확도 시험용 파일: ?rel=사람/작품.txt
                q = parse_qs(u.query)
                rel = q.get("rel", [""])[0].replace("\\", "/")
                parts = [x for x in rel.split("/") if x]
                labels = {"사람": 0, "human": 0, "ai": 1, "AI": 1, "혼합": 2, "mixed": 2}
                lab = next((labels[x] for x in parts[:-1] if x in labels), None)
                if lab is None:
                    return self._json({"skipped": True})
                d = os.path.join(UPLOAD, "_eval", str(lab))
                os.makedirs(d, exist_ok=True)
                # 다른 폴더의 같은 이름 파일이 덮어쓰지 않도록 상대 경로 전체를 이름에 넣는다
                path = os.path.join(d, safe_name("__".join(parts[:-1] + [parts[-1]])))
                with open(path, "wb") as f:
                    f.write(self._body())
                S.eval_state.setdefault("files", []).append((path, lab))
                return self._json({"label": lab})
            if p == "/api/eval-start":
                files = S.eval_state.get("files", [])
                if not files:
                    return self._json({"error": "'사람'·'AI' 폴더 안의 txt 파일을 찾지 못했습니다."}, 400)
                st = S.settings()
                S.eval_state = {"state": "running", "progress": 0.0, "files": files}
                threading.Thread(target=run_eval, args=(files, st["sensitivity"], st["translation"]),
                                 daemon=True).start()
                return self._json({"ok": True})
            if p == "/api/eval-reset":
                if S.eval_state.get("state") == "running":      # 시험 중인 파일을 지우지 않는다
                    return self._json({"running": True})
                shutil.rmtree(os.path.join(UPLOAD, "_eval"), ignore_errors=True)
                S.eval_state = {"state": "idle"}
                return self._json({"ok": True})
            return self._json({"error": "없는 주소"}, 404)
        except Exception:
            log_error(traceback.format_exc())
            return self._json({"error": "서버 오류"}, 500)


def _default_browser() -> str:
    """Windows 기본 브라우저 종류('chrome'/'edge'/'')."""
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                           r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoice")
        prog = winreg.QueryValueEx(k, "ProgId")[0].lower()
        return "chrome" if "chrome" in prog else "edge" if ("msedge" in prog or "edge" in prog) else ""
    except Exception:
        return ""


def _find(kind: str) -> str | None:
    rel = {"chrome": ("Google", "Chrome", "Application", "chrome.exe"),
           "edge": ("Microsoft", "Edge", "Application", "msedge.exe")}[kind]
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), os.environ.get("LOCALAPPDATA")):
        if base:
            p = os.path.join(base, *rel)
            if os.path.exists(p):
                return p
    return None


def find_app_browser():
    """창으로 띄울 브라우저(종류, 경로). 기본 브라우저가 크롬이면 크롬, 아니면 Edge를 먼저 쓴다."""
    if not sys.platform.startswith("win"):
        return None, None
    order = ["chrome", "edge"] if _default_browser() == "chrome" else ["edge", "chrome"]
    for kind in order:
        path = _find(kind)
        if path:
            return kind, path
    return None, None


COMMON_FLAGS = ["--no-first-run", "--no-default-browser-check", "--disable-sync",
                "--disable-background-networking", "--disable-component-update"]
BROWSER_FLAGS = {
    # 판독기 창 전용 프로필에서 계정 자동 로그인·동기화·번역 안내가 뜨지 않게 한다
    "edge": ["--disable-features=msImplicitSignin,msEdgeSyncConsent,msEdgeSignin,msEdgeFirstRunExperience,"
             "msEdgeSidebarV2,msEdgeShopping,msEdgeCollections,msEdgeWelcomePage,TranslateUI"],
    "chrome": ["--disable-features=Translate,TranslateUI,SigninIntercept,ChromeWhatsNewUI"],
}


def prepare_profile(kind: str) -> str:
    """판독기 창 전용 브라우저 프로필(평소 쓰는 크롬·Edge와 완전히 분리).
    로그인·동기화·비밀번호 저장을 끄는 설정을 매번 적어 둔다.
    이전 버전이 만든 프로필(계정 동기화 안내가 떴던 것)은 지우고 새로 만든다."""
    import json as _json
    old = os.path.join(HOME, "창설정")
    if os.path.isdir(old):
        shutil.rmtree(old, ignore_errors=True)
    prof = os.path.join(HOME, "창설정_" + kind)
    default = os.path.join(prof, "Default")
    os.makedirs(default, exist_ok=True)
    pref_path = os.path.join(default, "Preferences")
    try:
        with open(pref_path, encoding="utf-8") as f:
            pref = _json.load(f)
    except (OSError, ValueError):
        pref = {}
    pref.setdefault("signin", {}).update({"allowed": False, "allowed_on_next_startup": False})
    pref.setdefault("sync", {})["requested"] = False
    pref.setdefault("browser", {}).update({"has_seen_welcome_page": True, "show_home_button": False})
    pref.setdefault("translate", {})["enabled"] = False
    pref["credentials_enable_service"] = False
    pref.setdefault("autofill", {}).update({"enabled": False, "profile_enabled": False, "credit_card_enabled": False})
    try:
        with open(pref_path, "w", encoding="utf-8") as f:
            _json.dump(pref, f)
    except OSError:
        pass
    return prof


def window_geometry():
    """화면(작업 영역) 크기에 맞춘 창 크기와 가운데 위치. 단위는 Windows 배율이 반영된 논리 픽셀."""
    w, h, x0, y0 = 1360, 880, 0, 0
    try:
        import ctypes
        from ctypes import wintypes
        r = wintypes.RECT()
        ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)   # SPI_GETWORKAREA
        sw, sh = r.right - r.left, r.bottom - r.top
        if sw > 400 and sh > 300:
            w, h = min(1400, int(sw * 0.92)), min(940, int(sh * 0.92))
            x0, y0 = r.left + (sw - w) // 2, r.top + (sh - h) // 2
    except Exception:
        pass
    return w, h, x0, y0


def main(open_window: bool = True, port: int = 0):
    shutil.rmtree(UPLOAD, ignore_errors=True)
    os.makedirs(UPLOAD, exist_ok=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    proc = None
    if open_window:
        kind, exe = find_app_browser()
        if exe:
            import subprocess
            prof = prepare_profile(kind)
            w, h, x, y = window_geometry()
            proc = subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={prof}",
                                     f"--window-size={w},{h}", f"--window-position={x},{y}",
                                     *COMMON_FLAGS, *BROWSER_FLAGS[kind]])
        else:
            import webbrowser
            webbrowser.open(url)
    else:
        print(url, flush=True)
    threading.Thread(target=warm_up, daemon=True).start()
    # 창이 닫히면(앱 창 프로세스 종료 또는 신호 끊김) 서버도 끝낸다
    S.last_ping = time.time()
    started = time.monotonic()
    while True:
        time.sleep(2)
        gap = time.time() - S.last_ping
        if open_window and gap > 8 and sys.platform.startswith("win"):
            # Windows에서는 신호가 아니라 '창이 실제로 있는지'로 정한다. 최소화하거나 다른 창에 가려지면
            # 브라우저가 신호를 1분에 한 번으로 늦추므로, 창이 있는 동안에는 절대 끝내지 않는다.
            # 창이 없으면(닫힘) 브라우저의 뒤쪽 프로세스가 남아 있어도 바로 끝낸다.
            from .instance import find_window
            if time.monotonic() - started <= 15 or find_window():
                continue
            if proc is not None:
                break
        elif proc is not None and gap > 8 and proc.poll() is not None:
            break
        # 창을 확인할 수 없을 때만 쓰는 마지막 기준. 숨은 창의 신호 간격(60초)보다 충분히 길어야 한다.
        if open_window and gap > WINDOW_TIMEOUT:
            break
        if not open_window and os.environ.get("YDETECT_SERVER_FOREVER") != "1" and time.time() - S.last_ping > 600:
            break
    httpd.shutdown()
    shutil.rmtree(UPLOAD, ignore_errors=True)
