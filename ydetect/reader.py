"""문서 읽기와 분석용 정규화.

원칙: 원본 파일은 절대 고치지 않는다. 분석은 '분석용 사본'으로 하고,
사본의 글자 위치를 원본 위치로 되돌리는 표(offset map)를 함께 만든다.
(야문 txt의 제로폭 회원 표식도 원본에는 그대로 남는다.)
"""
from __future__ import annotations

import os
import unicodedata
import zipfile
import re
from dataclasses import dataclass

# 보이지 않는 글자: 분석에서만 뺀다
INVISIBLE = {
    "​", "‌", "‍", "⁠", "﻿", "­",
    "᠎", "⁡", "⁢", "⁣", "⁤",
}
# 모양만 같은 글자(공격·깨짐) → 분석용으로 통일
CONFUSABLE = {
    " ": " ", "　": " ", " ": " ", " ": " ", " ": " ",
    "“": '"', "”": '"', "‘": "'", "’": "'",
    "＂": '"', "＇": "'",
    "…": "…",
}


@dataclass
class Document:
    path: str
    original: str                 # 원본 글 (바꾸지 않음)
    text: str                     # 분석용 사본
    offset_map: object = None     # text[i] → original 위치(없으면 위치가 같음)
    encoding: str = "utf-8"
    removed_invisible: int = 0

    def to_original(self, i: int) -> int:
        if self.offset_map is None or len(self.offset_map) == 0:
            return i
        if i >= len(self.offset_map):
            return len(self.original)
        return int(self.offset_map[i])


def _decode(raw: bytes) -> tuple[str, str]:
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", "replace"), "utf-8-sig"
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", "replace"), "utf-16"
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            pass
    try:
        from charset_normalizer import from_bytes
        best = from_bytes(raw).best()
        if best is not None:
            return str(best), best.encoding
    except Exception:
        pass
    return raw.decode("utf-8", "replace"), "utf-8?"


def _read_epub(path: str) -> str:
    """EPUB 본문(xhtml)을 차례대로 이어 붙인다. 외부 라이브러리 없이 처리."""
    parts: list[str] = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        opf = next((n for n in names if n.endswith(".opf")), None)
        order: list[str] = []
        if opf:
            opf_xml = z.read(opf).decode("utf-8", "replace")
            base = os.path.dirname(opf)
            manifest = dict(re.findall(r'<item[^>]*id="([^"]+)"[^>]*href="([^"]+)"', opf_xml))
            manifest.update({k: v for v, k in re.findall(r'<item[^>]*href="([^"]+)"[^>]*id="([^"]+)"', opf_xml)})
            for idref in re.findall(r'<itemref[^>]*idref="([^"]+)"', opf_xml):
                href = manifest.get(idref)
                if href:
                    order.append(os.path.normpath(os.path.join(base, href)).replace("\\", "/"))
        if not order:
            order = sorted(n for n in names if n.endswith((".xhtml", ".html", ".htm")))
        for n in order:
            if n not in names:
                continue
            html = z.read(n).decode("utf-8", "replace")
            html = re.sub(r"(?is)<(script|style).*?</\1>", "", html)
            html = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h\d>", "\n", html)
            html = re.sub(r"<[^>]+>", "", html)
            html = (html.replace("&nbsp;", " ").replace("&lt;", "<").replace("&gt;", ">")
                    .replace("&quot;", '"').replace("&#39;", "'").replace("&amp;", "&"))
            parts.append(html.strip())
    return "\n\n".join(p for p in parts if p)


def _build_table() -> dict:
    t = {ord(k): v for k, v in CONFUSABLE.items() if len(v) == 1}
    for o in range(ord("！"), ord("～") + 1):          # 전각 영숫자·기호 → 반각 (한글·한자는 그대로)
        n = unicodedata.normalize("NFKC", chr(o))
        if len(n) == 1 and ord(n) not in t:
            t[o] = n
    for ch in INVISIBLE:
        t[ord(ch)] = None
    t[ord("\r")] = None                              # 줄바꿈은 \n 하나로
    return t


_TABLE = _build_table()
_REMOVE_RE = re.compile("[\r" + "".join(INVISIBLE) + "]")


def normalize_for_analysis(original: str):
    """분석용 사본과 위치 대응표를 만든다. 글자 하나씩 도는 대신 한 번에 바꿔 큰 소설도 빠르다.
    지워지는 글자(\r·보이지 않는 글자)가 없으면 위치가 그대로이므로 대응표를 만들지 않는다(None)."""
    text = original.translate(_TABLE)
    gone = [m.start() for m in _REMOVE_RE.finditer(original)]
    removed = sum(1 for i in gone if original[i] != "\r")
    if not gone:
        return text, None, removed
    import numpy as np
    omap = np.delete(np.arange(len(original), dtype=np.int64), gone)
    return text, omap, removed


def read_document(path: str) -> Document:
    if path.lower().endswith(".epub"):
        original, enc = _read_epub(path), "epub"
    else:
        with open(path, "rb") as f:
            original, enc = _decode(f.read())
    text, omap, removed = normalize_for_analysis(original)
    return Document(path=path, original=original, text=text, offset_map=omap,
                    encoding=enc, removed_invisible=removed)


def document_from_text(text: str, name: str = "붙여넣은 글") -> Document:
    t, omap, removed = normalize_for_analysis(text)
    return Document(path=name, original=text, text=t, offset_map=omap, removed_invisible=removed)
