"""Frozen model integration, safety of exact ranges and ordinary/legacy modes."""
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ydetect.pipeline import Analyzer, Options
from ydetect.reader import document_from_text
from ydetect.report import render
from ydetect.fiction_review import load_model, thresholds

class FictionReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text="🚪 "+(ROOT/"tests/samples/human_style.txt").read_text(encoding="utf-8").replace("버스는","버스\u200b는").replace("\n","\r\n")
        cls.an=Analyzer()
        cls.r=cls.an.analyze_document(document_from_text(cls.text))
    def test_model_and_exact_ranges(self):
        r=self.r; s=r["summary"]
        self.assertEqual(s["score_model"],"fiction-review-1.0.8")
        self.assertGreater(s["ai_rate"],0)
        self.assertLess(s["ai_rate"],1)
        hits=r["review_ranges"]
        self.assertTrue(hits)
        self.assertTrue(all(h["start"]<h["end"]<=len(self.text) for h in hits))
        self.assertTrue(all(h["start"]>=r["units"][h["unit"]]["start"] and h["end"]<=r["units"][h["unit"]]["end"] for h in hits))
        self.assertTrue(all(r["units"][h["unit"]]["verdict"] not in ("ai","mixed") for h in hits))
        self.assertAlmostEqual(s["share_review"],sum(h["chars"] for h in hits)/sum(u["chars"] for u in r["units"] if u["verdict"]!="unknown"))
        self.assertLessEqual(s["share_suspect"],1)
        self.assertIn('class="fine-review"',render(r,self.text))
    def test_sensitivity_monotonic(self):
        m=load_model()
        th=[thresholds(m,self.an.profile,s) for s in ("lenient","normal","strict")]
        for k in ("low","high"):
            self.assertEqual([x[k] for x in th],sorted(x[k] for x in th))
        for sens in ("strict","lenient"):
            r=Analyzer(Options(sensitivity=sens)).analyze_document(document_from_text(self.text))
            self.assertAlmostEqual(r["summary"]["ai_rate"],self.r["summary"]["ai_rate"])
    def test_excluded_internal_text_not_scored(self):
        text=self.text.replace("나는 대꾸", "\r\n[작품 소개]\r\n中文"+"\r\n[소개 끝]\r\n나는 대꾸",1)
        r=self.an.analyze_document(document_from_text(text))
        self.assertGreater(r["stats"]["excluded_chars"],0)
        for h in r["review_ranges"]:
            self.assertTrue(all(not r["paragraphs"][i].get("excluded") for i in h["paragraphs"]))
        self.assertAlmostEqual(r["summary"]["ai_rate"],self.r["summary"]["ai_rate"],delta=.000001)
    def test_legacy_custom_and_foreign(self):
        self.assertNotIn("score_model",Analyzer(Options(min_unit_chars=300)).analyze_document(document_from_text(self.text))["summary"])
        r=self.an.analyze_document(document_from_text("中文故事。"*500))
        self.assertEqual(r["summary"]["verdict"],"not_korean")
        self.assertFalse(r["review_ranges"])
if __name__=="__main__":unittest.main()
