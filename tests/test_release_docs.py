import re
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ydetect import __version__

class ReleaseDocsTests(unittest.TestCase):
    def test_manual_versions(self):
        template=(ROOT/"docs/manual_template.html").read_text(encoding="utf-8")
        manual=(ROOT/"docs/사용설명서.html").read_text(encoding="utf-8")
        self.assertIn("v"+__version__+" 사용 설명서",manual)
        imgs=iter(re.findall(r'src="(data:image/[^"]+)"',manual))
        expected=re.sub(r'\{IMG_[^}]+\}',lambda _:next(imgs),template.replace("{VER}",__version__))
        self.assertEqual(expected,manual)
        for s in (template,manual):
            self.assertIn("<b>"+__version__+"</b>",s)
            self.assertIn("판독 범위",s)
            self.assertIn("수동 지정",s)
        rc=(ROOT/"launcher/res.rc").read_text(encoding="utf-8")
        self.assertIn('VALUE "FileVersion", "'+__version__+'"',rc)
        self.assertTrue((ROOT/"RELEASE_CHECKLIST.md").exists())
if __name__=="__main__":unittest.main()
