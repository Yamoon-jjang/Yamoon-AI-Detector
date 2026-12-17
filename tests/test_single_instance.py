"""Cross-process Windows mutex regression, independent of the browser."""
import subprocess
import sys
import unittest
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


@unittest.skipUnless(sys.platform.startswith("win"), "Windows GUI mutex")
class SingleInstanceTests(unittest.TestCase):
    def test_mutex_blocks_second_process_and_releases(self):
        from ydetect.instance import Instance
        name = r"Local\YamoonAIDetector_test_" + uuid.uuid4().hex
        owner = Instance(name)
        self.assertTrue(owner.try_acquire())
        code = ("import sys; from ydetect.instance import Instance; "
                "i=Instance(sys.argv[1]); print(int(i.try_acquire())); i.close()")
        def attempt():
            return subprocess.check_output([sys.executable,"-c",code,name],cwd=ROOT,text=True,timeout=15).strip()
        try:
            self.assertEqual(attempt(),"0")
        finally:
            owner.close()
        self.assertEqual(attempt(),"1")


if __name__ == "__main__":
    unittest.main()
