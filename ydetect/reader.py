"""문서 읽기와 분석용 정규화.

원칙: 원본 파일은 절대 고치지 않는다. 분석은 '분석용 사본'으로 하고,
사본의 글자 위치를 원본 위치로 되돌리는 표(offset map)를 함께 만든다.
(야문 txt의 제로폭 회원 표식도 원본에는 그대로 남는다.)
"""
from __future__ import annotations

import codecs
import os
import posixpath
import unicodedata
import zipfile
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import unquote
from xml.etree import ElementTree as ET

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
        if self.offset_map is None:
            return i
        if i >= len(self.offset_map):
            return len(self.original)
        return int(self.offset_map[i])


# 수동 지정은 파일 하나에만 적용하고, 자동 판정의 성공 여부와 별개로 원본 바이트를 보존한다.
ENCODINGS = ("auto", "utf-8", "utf-8-sig", "cp949", "euc-kr", "utf-16",
             "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be",
             "shift-jis", "euc-jp", "gb18030", "big5", "windows-1252")
_BOMS = ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
         (codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF16_LE, "utf-16"),
         (codecs.BOM_UTF16_BE, "utf-16"))
_BAD_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f]")
_WIDE = ("utf-32-le", "utf-32-be", "utf-16-le", "utf-16-be")


class DecodeError(ValueError):
    """파일을 신뢰할 수 있게 읽지 못한 경우. 판독 불가(외국어)와 구별한다."""


def _few_controls(text: str) -> bool:
    """확실한 한국어 본문에 섞인 극소수의 제어문자(옛 문서 끝의 0x1A 등). 원본에는 그대로 두고 분석에서만 뺀다."""
    return len(_BAD_CONTROLS.findall(text)) <= max(3, len(text) // 2000) and _strong_korean(text)


def _checked(text: str, enc: str) -> str:
    if _BAD_CONTROLS.search(text) and not _few_controls(text):
        raise DecodeError(f"인코딩({enc})으로 읽었지만 비정상 제어문자가 있습니다. 다른 인코딩을 지정해 다시 판독하세요.")
    return text


# Windows CP949의 사용자 정의 영역은 Python cp949에 매핑이 없지만 유효한
# 이중 바이트다. Windows/ICU 매핑과 동일하게 PUA 문자로 보존한다.
def _cp949_private_use(error):
    if isinstance(error, UnicodeDecodeError):
        i = error.start
        pair = error.object[i:i + 2]
        if len(pair) == 2 and pair[0] in (0xc9, 0xfe) and 0xa1 <= pair[1] <= 0xfe:
            return chr(0xe000 + (94 if pair[0] == 0xfe else 0) + pair[1] - 0xa1), i + 2
    raise error


codecs.register_error("ydetect_cp949_pua", _cp949_private_use)


def _decode_codec(raw: bytes, enc: str) -> str:
    return raw.decode(enc, "ydetect_cp949_pua" if enc == "cp949" else "strict")


_COMMON_KO = frozenset("이다는의에고을를가한하지서로으기도사대수리자어아나게그니인일해있시내었것들정면만보라거요말았주우소오전")
_HANGUL = re.compile(r"[가-힣]")
_NONASCII = re.compile(r"[^\x00-\x7f\s]")


def _strong_korean(text: str) -> bool:
    """클린리더의 자주 쓰는 한글 검사를 참고하되 한국어 복구 후보는 더 보수적으로 인정."""
    sample = text if len(text) <= 100000 else text[:50000] + text[-50000:]
    nonascii = len(_NONASCII.findall(sample))
    han = _HANGUL.findall(sample)
    return (len(han) >= 40 and len(han) >= .8 * nonascii
            and sum(c in _COMMON_KO for c in han) >= .22 * len(han))


def _possible_damaged_korean(raw: bytes) -> bool:
    # 후보를 비교하기 위한 진단 전용. U+FFFD로 대체된 글을 판독/저장하지 않는다.
    # 정상 한국어의 극소수 손상으로 전체가 중국어로 바뀌는 것을 막는다.
    for enc in ("utf-8", "cp949"):
        t = raw.decode(enc, "replace")
        bad = t.count("\ufffd")
        if 0 < bad <= max(3, len(t) // 100) and _strong_korean(t):
            return True
    return False


def _decode(raw: bytes, encoding: str = "auto") -> tuple[str, str]:
    """명확한 BOM을 먼저 처리하고, NUL 구조를 가진 무BOM 유니코드를 UTF-8/CP949보다 먼저 확인한다.
    일반 UTF-8/CP949 파일은 기존 빠른 경로 유지. 모호한 레거시 인코딩은 수동 지정이 필요할 수 있다.
    임의의 깨진 글자로 치환하지 않는다.
    """
    if encoding not in ENCODINGS:
        raise DecodeError("지원하지 않는 인코딩입니다.")
    if encoding != "auto":
        try:
            txt = _decode_codec(raw, encoding)
            # endian을 직접 지정했을 때도 파일 맨 앞의 해당 BOM만 제거한다.
            for bom, enc in _BOMS:
                if raw.startswith(bom) and (encoding == enc or
                    (encoding in _WIDE and raw.startswith({
                        "utf-16-le": codecs.BOM_UTF16_LE, "utf-16-be": codecs.BOM_UTF16_BE,
                        "utf-32-le": codecs.BOM_UTF32_LE, "utf-32-be": codecs.BOM_UTF32_BE,
                    }[encoding])) or (encoding == "utf-8" and enc == "utf-8-sig")):
                    if txt.startswith("\ufeff"):
                        txt = txt[1:]
                    break
            return _checked(txt, encoding), encoding
        except UnicodeError as e:
            raise DecodeError(f"{encoding} 인코딩으로 읽지 못했습니다. 다른 인코딩을 선택하세요.") from e

    # UTF-32 LE BOM은 UTF-16 LE BOM과 앞 두 바이트가 같으므로 반드시 더 긴 BOM 먼저.
    for bom, enc in _BOMS:
        if raw.startswith(bom):
            try:
                return _checked(raw.decode(enc), enc), enc
            except UnicodeError as e:
                raise DecodeError(f"{enc} BOM이 있지만 파일이 손상되었거나 불완전합니다.") from e

    if b"\x00" in raw and raw.count(b"\x00") <= 3:
        # 한국어 평문 끝 등에 NUL 몇 개만 붙은 파일. UTF-16/32라면 NUL이 훨씬 많다.
        for enc in ("utf-8", "cp949"):
            try:
                return _checked(_decode_codec(raw, enc), enc), enc
            except (UnicodeError, DecodeError):
                pass
    if b"\x00" in raw:
        # NUL이 있는 평문은 정상 UTF-8/CP949로 받아들이지 않는다.
        # 바이트 정렬 상태가 강하게 뒷받침하는 후보만 선택한다. 짧거나 모호하면 수동 지정.
        sample = raw[:65536]
        options = []
        for enc in _WIDE:
            width = 4 if enc.startswith("utf-32") else 2
            if len(raw) % width:
                continue
            # UTF-32의 두 상위 바이트가 0인 구조, UTF-16의 ASCII 공백/개행 정렬.
            test = sample[:len(sample) // width * width]
            endian = enc.endswith("le")
            if width == 4:
                high = test[2::4] + test[3::4] if endian else test[0::4] + test[1::4]
                if high and high.count(0) / len(high) < .80:
                    continue
            try:
                txt = codecs.getincrementaldecoder(enc)().decode(test, final=len(test) == len(raw))
                _checked(txt, enc)
            except (UnicodeError, DecodeError):
                continue
            anchors = sum(txt.count(c) for c in " \t\r\n.!?,")
            # ASCII 전용 UTF-16/32도 구조로 판별. 글자가 거의 없는 파일은 수동 지정.
            ascii_letters = sum(txt.count(c) for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
            if anchors >= 2 or ascii_letters >= 3:
                options.append((anchors + ascii_letters, enc))
        options.sort(reverse=True)
        if options and (len(options) == 1 or options[0][0] > options[1][0]):
            enc = options[0][1]
            try:
                return _checked(raw.decode(enc), enc), enc
            except (UnicodeError, DecodeError):
                pass
        raise DecodeError("NUL 문자가 있는 파일의 인코딩이 불확실합니다. UTF-16/32 LE 또는 BE를 지정해 다시 판독하세요.")

    try:
        return _checked(raw.decode("utf-8"), "utf-8"), "utf-8"
    except (UnicodeError, DecodeError):
        pass
    korean = None
    try:
        korean = _checked(_decode_codec(raw, "cp949"), "cp949")
        if _strong_korean(korean):
            return korean, "cp949"
    except (UnicodeError, DecodeError):
        pass
    if korean is None and _possible_damaged_korean(raw):
        raise DecodeError("한국어 원문으로 보이지만 일부 바이트가 손상되었거나 인코딩이 섞여 있습니다. 원본을 보존하고 인코딩을 확인하세요. 중국어 등으로 임의 변환하지 않았습니다.")
    try:
        from charset_normalizer import from_bytes
        best = from_bytes(raw).best()
        if best is not None:
            candidate = _checked(_decode_codec(raw, best.encoding), best.encoding)
            # 정상 한글의 짧은 문장/한자 병기는 기존 CP949 우선 정책 유지.
            # 자주 쓰이는 한글이 부족하고 다른 언어 후보의 일관성이 명확할 때만 비교 후보 사용.
            if korean is None or best.encoding == "cp949" or best.coherence >= .15:
                return candidate, best.encoding
    except (UnicodeError, DecodeError, LookupError, ImportError):
        pass
    if korean is not None:
        return korean, "cp949"
    raise DecodeError("텍스트 인코딩을 확인하지 못했습니다. 파일의 인코딩을 지정해 다시 판독하세요.")


def _xml_text(raw: bytes) -> str:
    # EPUB XML은 UTF-8/16이 표준. 선언이 있는 구형 HTML도 읽되 손상 문자는 묵인하지 않음.
    for bom, enc in _BOMS:
        if raw.startswith(bom):
            return _decode(raw)[0]
    if b"\x00" in raw:
        return _decode(raw)[0]
    m = re.search(rb"<\?xml[^>]*encoding\s*=\s*['\"]([A-Za-z0-9_-]+)", raw[:512], re.I)
    if not m:
        m = re.search(rb"<meta[^>]*charset\s*=\s*['\"]?([A-Za-z0-9_-]+)", raw[:2048], re.I)
    if m:
        try:
            enc = m.group(1).decode("ascii")
            return _checked(raw.decode(enc), enc)
        except (UnicodeError, LookupError) as e:
            raise DecodeError("EPUB 내부 문서의 인코딩 선언과 실제 데이터가 다릅니다.") from e
    return _decode(raw)[0]


class _BookText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = []

    def handle_starttag(self, tag, attrs):
        if tag in ("head", "script", "style"):
            self.skip.append(tag)
        elif not self.skip and tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.pop()
        elif tag in ("p", "div", "li", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _read_epub(path: str) -> str:
    """컨테이너가 가리키는 OPF의 spine 순서와 XML 선언을 사용한다."""
    parts: list[str] = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        opf = None
        if "META-INF/container.xml" in names:
            root = ET.fromstring(_xml_text(z.read("META-INF/container.xml")))
            opf = next((e.get("full-path") for e in root.iter()
                        if e.tag.rsplit("}", 1)[-1] == "rootfile" and e.get("full-path")), None)
            if opf and opf not in names:
                raise DecodeError("EPUB 목차 파일이 없습니다.")
        if not opf:
            opf = next((n for n in names if n.lower().endswith(".opf")), None)
        order: list[str] = []
        if opf:
            root = ET.fromstring(_xml_text(z.read(opf)))
            manifest = {e.get("id"): e.get("href") for e in root.iter()
                        if e.tag.rsplit("}", 1)[-1] == "item" and e.get("id") and e.get("href")}
            for e in root.iter():
                if e.tag.rsplit("}", 1)[-1] != "itemref":
                    continue
                href = manifest.get(e.get("idref"))
                if not href:
                    raise DecodeError("EPUB 목차의 본문 참조를 찾을 수 없습니다.")
                n = posixpath.normpath(posixpath.join(posixpath.dirname(opf), unquote(href.split("#", 1)[0])))
                if n not in names:
                    raise DecodeError("EPUB 목차에 있는 본문 파일이 없습니다.")
                order.append(n)
        if not order:
            order = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
        for n in order:
            parser = _BookText()
            parser.feed(_xml_text(z.read(n)))
            parser.close()
            parts.append("".join(parser.parts).strip())
    return "\n\n".join(p for p in parts if p)


_CONTROL_CODES = [o for o in range(0xa0) if _BAD_CONTROLS.match(chr(o))]


def _build_table() -> dict:
    t = {ord(k): v for k, v in CONFUSABLE.items() if len(v) == 1}
    for o in range(ord("！"), ord("～") + 1):          # 전각 영숫자·기호 → 반각 (한글·한자는 그대로)
        n = unicodedata.normalize("NFKC", chr(o))
        if len(n) == 1 and ord(n) not in t:
            t[o] = n
    for ch in INVISIBLE:
        t[ord(ch)] = None
    for o in _CONTROL_CODES:
        t[o] = None
    t[ord("\r")] = "\n"                             # 단독 CR은 줄바꿈
    t[ord("\u2028")] = "\n"
    for ch in "\v\f\x85":
        t[ord(ch)] = "\n"
    t[ord("\u2029")] = "\n"
    return t


_TABLE = _build_table()
_REMOVE_RE = re.compile(r"\r(?=\n)|[" + "".join(INVISIBLE)
                        + "".join(map(re.escape, map(chr, _CONTROL_CODES))) + "]")
_JAMO_RE = re.compile(r"[\u1100-\u1112][\u1161-\u1175][\u11a8-\u11c2]?|[\uac00-\ud7a3][\u11a8-\u11c2]")


def normalize_for_analysis(original: str):
    """분석용 사본과 위치 대응표를 만든다. 글자 하나씩 도는 대신 한 번에 바꿔 큰 소설도 빠르다.
    지워지는 글자(\r·보이지 않는 글자)가 없으면 위치가 그대로이므로 대응표를 만들지 않는다(None)."""
    # 먼저 CRLF의 CR 및 보이지 않는 글자의 원문 위치를 보존.
    gone = [m.start() for m in _REMOVE_RE.finditer(original)]
    removed = sum(1 for i in gone if original[i] != "\r")
    # CRLF는 하나의 LF로 바꾸고 단독 CR은 LF로 살린다.
    text = original.replace("\r\n", "\n").translate(_TABLE)
    omap = None
    if gone:
        import numpy as np
        omap = np.delete(np.arange(len(original), dtype=np.int64), gone)
    # NFC 전체 변환이 아닌 현대 한글 자모 합성만 적용. 원본 위치는 첫 자모를 가리킨다.
    merges = []
    def compose(m):
        result = unicodedata.normalize("NFC", m.group())
        if len(result) < len(m.group()):
            merges.extend(range(m.start() + len(result), m.end()))
        return result
    if _JAMO_RE.search(text):
        old_len = len(text)
        text = _JAMO_RE.sub(compose, text)
        if merges:
            import numpy as np
            if omap is None:
                omap = np.arange(old_len, dtype=np.int64)
            omap = np.delete(omap, merges)
    return text, omap, removed


def read_document(path: str, encoding: str = "auto") -> Document:
    if path.lower().endswith(".epub"):
        try:
            original, enc = _read_epub(path), "epub"
        except RuntimeError as e:          # 암호(DRM)·지원하지 않는 압축
            raise DecodeError("암호가 걸렸거나 지원하지 않는 방식으로 압축된 EPUB이라 읽을 수 없습니다.") from e
        except (zipfile.BadZipFile, ET.ParseError, KeyError) as e:
            raise DecodeError("EPUB 파일 또는 내부 목차가 손상되었습니다.") from e
    else:
        with open(path, "rb") as f:
            original, enc = _decode(f.read(), encoding)
    text, omap, removed = normalize_for_analysis(original)
    return Document(path=path, original=original, text=text, offset_map=omap,
                    encoding=enc, removed_invisible=removed)


def document_from_text(text: str, name: str = "붙여넣은 글") -> Document:
    t, omap, removed = normalize_for_analysis(text)
    return Document(path=name, original=text, text=t, offset_map=omap, removed_invisible=removed)
