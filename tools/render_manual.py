"""Rebuild distributed manual from its template and existing embedded screenshots."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ydetect import __version__

def render_manual():
    template = (ROOT/"docs/manual_template.html").read_text(encoding="utf-8")
    output = ROOT/"docs/사용설명서.html"
    images = re.findall(r'src="(data:image/[^"]+)"', output.read_text(encoding="utf-8"))
    slots = re.findall(r'\{IMG_[^}]+\}', template)
    if len(images) != len(slots):
        raise ValueError("설명서 그림 개수가 일치하지 않습니다. 그림을 확인하세요.")
    it = iter(images)
    result = re.sub(r'\{IMG_[^}]+\}', lambda _: next(it), template.replace("{VER}", __version__))
    output.write_text(result, encoding="utf-8", newline="\n")
if __name__ == "__main__":
    render_manual()
