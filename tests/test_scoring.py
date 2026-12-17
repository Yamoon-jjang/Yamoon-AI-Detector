"""Specific justified fixes; scores remain an uncalibrated heuristic."""
import sys
import tempfile
import csv
from contextlib import redirect_stderr
from io import StringIO
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ydetect.combine import aggregate, Profile
from ydetect.pipeline import Analyzer
from ydetect.reader import document_from_text
from ydetect.signals.stylometry import spacing_deviation, unit_features

class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.an=Analyzer()
    def test_missing_samples_neutral(self):
        s=SimpleNamespace(text="그는 떠났다.",dialogue=False,toks=None)
        u=SimpleNamespace(sentences=[s])
        f=unit_features(u,[300],spaced="그는 떠났다.")
        for key in ("C01_sent_len_cv","C03_start_repeat","C04_mid_len_ratio","C10_para_len_cv","C02_ending_entropy","C09_trigram_repeat"):
            self.assertIsNone(f[key],key)
        self.assertEqual(f["C13_spacing_dev"],0)
        self.assertEqual(f["K06_spacing_positions"],0)
    def test_spacing_positions_correct(self):
        self.assertGreater(spacing_deviation("한 글자","한글 자"),0)
        self.assertEqual(spacing_deviation("한 글자","한  글자"),0)
        self.assertIsNone(spacing_deviation("한글","다른글"))
    def test_contextual_response_not_proof(self):
        for line in ("물론입니다!","다음은 제가 받은 편지입니다.","아래는 우리 마을 지도입니다."):
            t=("나는 골목의 낡은 우편함을 열었다. 작은 메모가 나왔다.\n\n"*8)+line
            r=self.an.analyze_document(document_from_text(t))
            self.assertEqual(r["summary"]["direct_evidence"],0,line)
        t=("나는 골목을 걸어갔다.\n\n"*12)+"아래는 요청하신 소설입니다. 도움이 되셨길 바랍니다!"
        r=self.an.analyze_document(document_from_text(t))
        self.assertGreater(r["summary"]["direct_evidence"],0)
    def test_calibration_one_class_refused(self):
        from ydetect.cli import main
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"features.csv"; dest=Path(d)/"profile.json"
            with src.open("w",encoding="utf-8",newline="") as f:
                w=csv.writer(f); w.writerow(["author","label","C01_sent_len_cv"])
                w.writerows([["a",0,0.1],["b",0,0.2],["c",0,0.3]])
            with redirect_stderr(StringIO()):
                self.assertEqual(main(["calibrate", str(src), "-o", str(dest)]),1)
            self.assertFalse(dest.exists())
    def test_unknown_breaks_suspicious_run(self):
        u=lambda v:{"verdict":v,"chars":400,"prob":.7,"raw_prob":.7}
        r=aggregate([u("mixed"),u("unknown"),u("mixed")],self.an.profile,"normal",False)
        self.assertEqual(r["longest_run"],1)
        self.assertAlmostEqual(r["coverage"],2/3)
if __name__=="__main__": unittest.main(verbosity=2)
