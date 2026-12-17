"""Encoding, original text, browser offsets, and coverage regressions."""
import codecs
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ydetect.reader import DecodeError, _decode, read_document, document_from_text
from ydetect.pipeline import Analyzer, is_korean
from ydetect.report import render

TEXT = """제1화 비 오는 밤

민수는 우산을 접고 현관에 섰다. 그는 숨을 깊이 들이켰다. 비에 젖은 종이 봉투를 식탁 위에 올렸다.
"춥지?" 누나가 물었다. 그는 고개를 저으며 손수건을 찾았다.

""" * 6

class EncodingTests(unittest.TestCase):
    def test_same_korean_all_encodings(self):
        an = Analyzer()
        expected = an.analyze_document(document_from_text(TEXT))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "한글 %20.txt"
            for enc in ("utf-8", "utf-8-sig", "cp949", "euc-kr", "utf-16",
                        "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"):
                with self.subTest(enc=enc):
                    data = TEXT.encode(enc)
                    path.write_bytes(data)
                    got, doc = an.analyze_file(str(path))
                    self.assertEqual(doc.original, TEXT)
                    for key in ("units", "marks", "language", "paragraphs", "summary"):
                        self.assertEqual(got[key], expected[key], key)
                    self.assertEqual(path.read_bytes(), data)
    def test_windows_cp949_private_use(self):
        # 실제 제보에서 발견된 Windows 사용자 정의 문자. 소설 내용은 사용하지 않음.
        before = ("할머니는 편지를 접고 손주에게 다가갔다.\r\n" * 50).encode("cp949")
        after = ("창밖으로 노을이 비쳐 들어왔다.\r\n" * 50).encode("cp949")
        raw = before + b"\xc9\xbf" + after
        expected = before.decode("cp949") + "\ue01e" + after.decode("cp949")
        for enc in ("auto", "cp949"):
            self.assertEqual(_decode(raw, enc), (expected, "cp949"))
        for lead, base in ((0xc9, 0xe000), (0xfe, 0xe05e)):
            pairs = b"".join(bytes((lead, i)) for i in range(0xa1, 0xff))
            self.assertEqual(_decode(pairs, "cp949")[0], "".join(chr(base+i) for i in range(94)))
        with self.assertRaises(DecodeError):
            _decode(before + b"\x81\x40" + after)
    def test_legacy_foreign_not_misread_as_korean(self):
        for enc, sentence in (("gb18030", "这是一本中国小说。这个故事讲述了一个年轻人在大城市里寻找自己的生活。他走在街上，看见朋友正在等待他。"),
                              ("euc-jp", "これは日本語の小説です。彼女は駅の前で友人を待っていた。雨が降っていたので、傘を開いて歩き出した。")):
            data = sentence * 20
            text, _ = _decode(data.encode(enc))
            self.assertEqual(text, data)
            self.assertFalse(is_korean(text)[0])
    def test_wide_boms(self):
        for bom, enc in ((codecs.BOM_UTF16_BE, "utf-16-be"), (codecs.BOM_UTF32_BE, "utf-32-be")):
            self.assertEqual(_decode(bom + TEXT.encode(enc))[0], TEXT)
    def test_manual(self):
        for enc, sample in [("shift-jis", "これは日本語の小説です。"), ("gb18030", "这是中国小说。"),
                            ("utf-16-le", "한글"), ("cp949", "한글 소설")]:
            self.assertEqual(_decode(sample.encode(enc), enc)[0], sample)
        for data, enc in [(b"\xff", "utf-8"), (b"\xff\xfe\x00", "auto"), (b"\x00\x01\x02", "auto")]:
            with self.assertRaises(DecodeError):
                _decode(data, enc)
    def test_newline_nfd_offsets(self):
        base = "첫 문장.\n\n그는 숨을 깊이 들이켰다.\n\n마지막 문단."
        for newline in ("\r\n", "\r", "\u2028"):
            raw = unicodedata.normalize("NFD", base.replace("\n", newline))
            doc = document_from_text(raw)
            self.assertEqual(doc.text, base)
            self.assertTrue(is_korean(doc.text)[0])
            a = base.index("숨"); b = a+1
            self.assertEqual(unicodedata.normalize("NFC", raw[doc.to_original(a):doc.to_original(b)]), "숨")
        self.assertEqual(document_from_text("\u200b").to_original(0), 1)
    def test_epub(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"책.epub"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="OPS/책.opf"/></rootfiles></container>')
                z.writestr("OPS/책.opf", '<package><manifest><item id="a" href="a.xhtml"/><item id="z" href="z.xhtml"/></manifest><spine><itemref idref="z"/><itemref idref="a"/></spine></package>')
                z.writestr("OPS/a.xhtml", '<html><body><p>두 번째 &amp; 끝.</p></body></html>')
                z.writestr("OPS/z.xhtml", '<?xml version="1.0" encoding="UTF-16"?><html><head><title>제목 제외</title></head><body><p>첫 번째 &#x1F600;</p><script>제외</script></body></html>'.encode("utf-16"))
            self.assertEqual(read_document(str(p)).original, "첫 번째 😀\n\n두 번째 & 끝.")
            p.write_bytes(b"broken")
            with self.assertRaises(DecodeError): read_document(str(p))
    def test_unknown_sentences_and_report(self):
        an = Analyzer()
        for t in ("아주 짧은 글.", "这是中文小说。" * 30):
            r = an.analyze_document(document_from_text(t))
            self.assertEqual(r["summary"]["coverage"], 0)
            self.assertIsNone(r["summary"].get("ai_rate"))
            self.assertEqual(r["stats"]["judged_sentences"], 0)
            self.assertTrue(all(s["prob"] is None for s in r["sentences"]))
            self.assertIn("판독 범위", render(r,t))
    @unittest.skipUnless(shutil.which("node"), "Node is unavailable")
    def test_browser_utf16_offsets(self):
        html=(ROOT/"web/index.html").read_text(encoding="utf-8")
        fn=html[html.index("function mapWebOffsets"):html.index("async function getResult")]
        orig="🚪첫 한글😀 두 번째 𠀀 끝"
        a=orig.index("한글"); b=a+2
        r={"original":orig,"result":{"paragraphs":[{"start":0,"end":len(orig)}],"units":[{"start":a,"end":b}],"marks":[{"start":a,"end":b}],"traces":[{"examples":[{"start":a,"end":b}]}]}}
        script=fn+"\nconst r=mapWebOffsets("+json.dumps(r)+"); const x=r.result.marks[0]; if(r.original.slice(x.start,x.end)!=='한글'||r.result.paragraphs[0].end!==r.original.length)process.exit(1);"
        subprocess.run(["node","-e",script],check=True)
if __name__=="__main__": unittest.main(verbosity=2)
