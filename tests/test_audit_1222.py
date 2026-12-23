"""2026-12-22 정밀 점검에서 확인한 문제의 회귀 시험."""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ydetect import server
from ydetect.combine import aggregate
from ydetect.instance import APP_TITLE, is_app_title
from ydetect.pipeline import Analyzer
from ydetect.reader import DecodeError, _decode, document_from_text
from ydetect.signals.patterns import PatternDictionary

KO = "그는 창문을 열고 바람을 맞으며 오래도록 서 있었다. 어머니는 아무 말도 하지 않고 고개를 끄덕였다.\r\n" * 60


class PatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rx = {p.id: p.regex for p in PatternDictionary().patterns}

    def check(self, pid, yes, no):
        for s in yes:
            self.assertTrue(self.rx[pid].search(s), (pid, s))
        for s in no:
            self.assertFalse(self.rx[pid].search(s), (pid, s))

    def test_chatbot_request(self):
        self.check("CB04", ["요청하신 단편 소설의 도입부 초안입니다.", "요청하신 대로 수정한 글입니다.",
                            "요청하신 이야기를 작성해 보았습니다.", "말씀하신 설정으로 이야기를 새로 써 보았습니다.",
                            "말씀하신 내용을 반영한 버전입니다."],
                   ["아버지께서 말씀하신 이야기를 떠올렸다.", "의뢰인이 요청하신 물건을 두고 글쎄 하고 웃었다.",
                    "선생이 말씀하신 대로 그는 글을 고쳐 썼다."])

    def test_ai_self(self):
        self.check("CB06", ["저는 AI입니다.", "저는 AI 언어 모델이라서", "인공지능으로서 저는", "AI 모델로서"],
                   ["인공지능으로서 그것은 완벽에 가까웠다.", "저는 AIDS 병동에서 일했습니다."])

    def test_human_marks(self):
        self.check("HU02", ["헐, 진짜?", "헐"], ["그는 헐떡이며 뛰었다", "옷이 헐렁했다"])

    def test_not_a_but_b(self):
        self.check("ST01", ["우연이 아니라 필연이었다", "책이 아니라 용기였다"], ["그런 것이 아니라 한다"])


class VerdictTests(unittest.TestCase):
    def test_one_or_two_units_not_ai_without_direct(self):
        an = Analyzer()
        u = {"verdict": "ai", "chars": 400, "prob": .95, "raw_prob": .95}
        self.assertEqual(aggregate([u], an.profile, "normal", False)["verdict"], "mixed")
        self.assertEqual(aggregate([u] * 3, an.profile, "normal", False)["verdict"], "ai")
        self.assertEqual(aggregate([u], an.profile, "normal", True)["verdict"], "ai")


class ControlCharTests(unittest.TestCase):
    def test_few_controls_read_and_mapped(self):
        for enc in ("utf-8", "cp949"):
            for bad in ("\x1a", "\x08", "\x00"):
                raw = (KO + bad).encode(enc)
                for how in ("auto", enc):
                    self.assertEqual(_decode(raw, how), (KO + bad, enc))
        d = document_from_text("그는 갔\x1f다. 끝")
        self.assertEqual(d.text, "그는 갔다. 끝")
        self.assertEqual(d.original[d.to_original(d.text.index("다"))], "다")

    def test_many_controls_still_refused(self):
        with self.assertRaises(DecodeError):
            _decode((KO + "\x01" * 200).encode("utf-8"))


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_window_title(self):
        self.assertTrue(is_app_title(APP_TITLE))
        self.assertTrue(is_app_title(APP_TITLE + " - Google Chrome"))
        self.assertFalse(is_app_title(APP_TITLE + " v1.0.10 사용 설명서 - Google Chrome"))

    def test_percent_folder(self):
        with mock.patch.object(server, "INI", str(self.dir / "a.ini")):
            s = server.State()
            s.save_settings({"out_dir": "D:/100%소설"})
            self.assertEqual(server.State().settings()["out_dir"], "D:/100%소설")

    def test_report_names(self):
        def put(stem, sha):
            (self.dir / (stem + ".판독.json")).write_text(json.dumps({"sha1": sha}, separators=(",", ":")), encoding="utf-8")
        name = lambda sha: server.report_stem(str(self.dir), "1.txt", sha)
        self.assertEqual(name("aa"), "1")
        put("1", "aa")
        self.assertEqual(name("aa"), "1")
        self.assertEqual(name("bb"), "1 (2)")

    def test_result_kept_when_report_fails(self):
        src = self.dir / "글.txt"
        src.write_text(KO, encoding="utf-8")
        blocker = self.dir / "파일"
        blocker.write_text("x")
        job = {"id": "t1", "name": "글.txt", "path": str(src), "state": "waiting"}
        S = server.S
        st = dict(S.settings(), out_dir=str(blocker / "하위"))
        with mock.patch.object(S, "settings", lambda: st), mock.patch.object(server, "log_error"):
            S.jobs["t1"] = job
            S.queue.append("t1")
            try:
                server.run_queue()
            finally:
                S.jobs.pop("t1")
        self.assertEqual(job["state"], "done")
        self.assertIsNotNone(job["result"])
        self.assertIn("보고서를 저장하지 못했습니다", job["save_error"])


class WindowLoopTests(unittest.TestCase):
    """main()의 종료 조건: 시계를 빨리 돌려 확인한다(창·브라우저는 흉내)."""
    def run_main(self, window_until, limit=2000, platform="win32"):
        clock = [1000.0]
        start = clock[0]

        class Clock:
            time = staticmethod(lambda: clock[0])
            monotonic = staticmethod(lambda: clock[0])
            strftime = staticmethod(lambda *a: "")

            @staticmethod
            def sleep(s):
                clock[0] += s
                t = clock[0] - start
                if t < window_until and t % 60 == 0:       # 숨은 창: 1분에 한 번만 신호
                    server.S.last_ping = clock[0]
                if t > limit:
                    raise TimeoutError
        proc = mock.Mock()
        proc.poll.return_value = None
        fake = mock.Mock(platform=platform)
        with mock.patch.object(server, "time", Clock), mock.patch.object(server, "sys", fake), \
                mock.patch.object(server, "find_app_browser", lambda: ("chrome", "x")), \
                mock.patch.object(server, "prepare_profile", lambda k: "p"), \
                mock.patch.object(server, "warm_up", lambda: None), \
                mock.patch("subprocess.Popen", lambda *a, **k: proc), \
                mock.patch("ydetect.instance.find_window", lambda: 1 if clock[0] - start < window_until else None):
            try:
                server.main()
            except TimeoutError:
                return None
        return clock[0] - start

    def test_minimized_window_keeps_server(self):
        self.assertIsNone(self.run_main(10 ** 9))
        self.assertIsNone(self.run_main(10 ** 9, platform="linux"))

    def test_closed_window_stops_server(self):
        t = self.run_main(600)
        self.assertGreaterEqual(t, 600)
        self.assertLess(t, 615)


if __name__ == "__main__":
    unittest.main()
