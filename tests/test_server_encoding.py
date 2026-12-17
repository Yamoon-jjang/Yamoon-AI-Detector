"""Real HTTP and report roundtrip using the source or packaged app."""
import argparse
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--app-dir")
args, rest = parser.parse_known_args()
if args.app_dir:
    sys.argv = [sys.argv[0], *rest]
ROOT = Path(args.app_dir).resolve() if args.app_dir else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ydetect import server

TEXT = ("창문을 열었다. 바람이 불어왔다. 나는 주머니에 작은 열쇠를 넣고 길을 나섰다. "
        "동생이 문 앞에 서 있었다. 숨을 깊이 들이켰다.\r\n\r\n") * 10

class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        d = Path(cls.temp.name)
        cls.old = (server.S, server.UPLOAD, server.INI, server.LOG)
        server.UPLOAD = str(d / "uploads")
        server.INI = str(d / "config.ini")
        server.LOG = str(d / "error.txt")
        server.S = server.State()
        server.S.save_settings({"out_dir": str(d / "out")})
        cls.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.base = f"http://127.0.0.1:{cls.http.server_address[1]}"
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()
        server.S, server.UPLOAD, server.INI, server.LOG = cls.old
        cls.temp.cleanup()
    def request(self, path, data=None):
        headers = {}
        if isinstance(data,dict):
            data=json.dumps(data,ensure_ascii=False).encode("utf-8")
            headers={"Content-Type":"application/json"}
        req=Request(self.base+path, data=data, headers=headers)
        try:
            with urlopen(req,timeout=40) as response:
                self.assertIn("utf-8",response.headers["Content-Type"].lower())
                return json.load(response)
        except HTTPError as e:
            return json.load(e)
    def byid(self,jid):
        return next(j for j in self.request("/api/state")["jobs"] if j["id"]==jid)
    def run_job(self,jid):
        self.request("/api/run",{"ids":[jid]})
        end=time.monotonic()+90
        while time.monotonic()<end:
            st=self.request("/api/state")
            if not st["running"]:
                return next(j for j in st["jobs"] if j["id"]==jid)
            time.sleep(.05)
        self.fail("worker timeout")
    def test_roundtrip_encoding_reselection_and_reports(self):
        name="한글 %20 소설.txt"
        data=TEXT.encode("utf-16-be")
        jid=self.request("/api/upload?name="+quote(name),data)["id"]
        self.assertEqual(self.byid(jid)["name"], name)
        self.assertTrue(self.request("/api/encoding",{"id":jid,"encoding":"utf-8"})["ok"])
        j=self.run_job(jid)
        self.assertEqual(j["state"],"error")
        self.assertIn("인코딩",j["error"])
        self.assertTrue(self.request("/api/encoding",{"id":jid,"encoding":"auto"})["ok"])
        j=self.run_job(jid)
        self.assertEqual(j["state"],"done",j.get("error"))
        self.assertEqual(j["encoding"],"utf-16-be")
        r=self.request("/api/result/"+jid)
        self.assertEqual(r["original"],TEXT)
        self.assertEqual(r["result"]["encoding"],"utf-16-be")
        self.assertTrue(r["result"]["language"]["korean"])
        self.assertEqual(Path(server.S.jobs[jid]["path"]).read_bytes(),data)
        out=Path(server.S.settings()["out_dir"])
        self.assertTrue((out/(Path(name).stem+".판독.html")).exists())
        with urlopen(self.base+"/api/report/"+jid) as resp:
            page=resp.read().decode("utf-8")
            self.assertIn("인코딩: utf-16-be",page)
            self.assertIn("판독 범위",page)
        self.assertTrue(self.request("/api/encoding",{"id":jid,"encoding":"utf-16-be"})["ok"])
        self.assertEqual(self.byid(jid)["state"],"waiting")
        self.assertIn("error",self.request("/api/result/"+jid))
        self.assertTrue((out/(Path(name).stem+".판독.html")).exists())
        self.assertEqual(self.run_job(jid)["state"],"done")
    def test_name_collision_and_windows_reserved_names(self):
        jid=self.request("/api/upload?name="+quote("같은이름.txt"),b"first")["id"]
        other=self.request("/api/upload?name="+quote("같은이름.epub"),b"second")["id"]
        self.assertEqual(self.byid(jid)["name"],"같은이름.txt")
        self.assertEqual(self.byid(other)["name"],"같은이름 (2).epub")
        self.assertEqual(server.safe_name("CON.txt"),"_CON.txt")
    def test_paste_crlf_and_duplicate(self):
        text=TEXT+"😀 마지막 문단."
        j=self.request("/api/paste",{"text":text})["id"]
        self.assertEqual(self.byid(j)["source"],"paste")
        self.assertIn("error",self.request("/api/encoding",{"id":j,"encoding":"cp949"}))
        self.assertEqual(self.run_job(j)["state"],"done")
        self.assertEqual(self.request("/api/result/"+j)["original"],text)
        self.assertEqual(self.request("/api/paste",{"text":text})["id"],j)
    def test_paste_minimum_body_and_metadata_only(self):
        marked = "[작품 소개]\n" + "소개문입니다. "*200 + "\n[소개 끝]\n[간략 요약]\n요약문.\n[요약 끝]"
        count_before=len(self.request("/api/state")["jobs"])
        for text in ("가"*499, "가 "*499, marked, marked+"\n"+"가"*499):
            r=self.request("/api/paste",{"text":text})
            self.assertIn("error",r)
        self.assertEqual(len(self.request("/api/state")["jobs"]),count_before)
        self.assertIn("id",self.request("/api/paste",{"text":"가"*500}))
        jid=self.request("/api/upload?name=metadata-only.txt",marked.encode("utf-8"))["id"]
        self.assertEqual(self.run_job(jid)["state"],"done")
        result=self.request("/api/result/"+jid)["result"]
        self.assertEqual(result["summary"]["verdict"],"unknown")
        self.assertEqual(result["summary"]["reason"],"no_body")
        self.assertEqual(result["stats"]["body_chars"],0)
        self.assertEqual(result["stats"]["units"],0)
        self.assertIn("본문 없음",result["summary"]["verdict_ko"])
        with urlopen(self.base+"/api/report/"+jid) as resp:
            self.assertIn("본문 없음",resp.read().decode("utf-8"))
    def test_eval_decode_error_does_not_abort(self):
        d=Path(self.temp.name)
        a=d/"human.txt"; a.write_text(TEXT,encoding="utf-8")
        b=d/"bad.txt"; b.write_bytes(b"\xff\xfe\x00")
        c=d/"foreign.txt"; c.write_text("English text."*40,encoding="utf-8")
        server.run_eval([(str(a),0),(str(b),1),(str(c),1)],"normal",False)
        e=server.S.eval_state
        self.assertEqual(e["state"],"done",e.get("error"))
        r=e["result"]
        self.assertEqual(r["decode_errors"],1)
        self.assertEqual(r["unknown"],1)
        self.assertIsNone(r["tpr"])
        self.assertEqual(r["coverage"]["ai"],0)
if __name__=="__main__": unittest.main(verbosity=2)
