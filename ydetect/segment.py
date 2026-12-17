"""구간 나누기: 회차 → 문단 → 문장, 그리고 판정 단위(최소 길이 이상으로 묶은 문단).

문장마다 대사/서술을 구분한다. 같은 표현이라도 대사 안에서는 사람 말투일 수 있어서
문장 형태 규칙은 이 구분을 꼭 본다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# 회차 제목: 클린리더·번역기와 같은 방향(번호가 있는 짧은 줄)
CHAPTER_RE = re.compile(
    r"^\s*(?:"
    r"[<\[【〈《(（]?\s*(?:제\s*)?\d{1,4}\s*(?:화|장|회|편|부|話|章|回)\b.*"
    r"|(?:第)\s*[\d一二三四五六七八九十百千零〇]+\s*[章回話话卷節节部集].*"
    r"|(?:chapter|ch\.|episode|ep\.)\s*\d+.*"
    r"|(?:프롤로그|에필로그|외전|번외|작가의\s*말|후기)\b.*"
    r"|\d{1,4}\s*[.)｜|]\s*\S.{0,40}"
    r")\s*$",
    re.IGNORECASE,
)
OPEN_Q = "\"'「『“‘"
DIALOGUE_LINE_RE = re.compile(r'^\s*["\'「『“‘]')


@dataclass
class Sentence:
    start: int
    end: int
    text: str
    dialogue: bool          # 대사(따옴표 안) 문장
    para: int               # 문단 번호
    toks: tuple | None = None  # 문체 분석용 요약(품사열, 종결 형태, 그/그녀 수) — 나누기 때 함께 만든다


@dataclass
class Paragraph:
    idx: int
    start: int
    end: int
    text: str
    chapter: int
    sentences: list[Sentence] = field(default_factory=list)
    excluded: bool = False      # 판정에서 뺀 문단(번역기가 붙인 작품 소개·요약 등)


@dataclass
class Chapter:
    idx: int
    title: str
    start: int
    end: int
    paragraphs: list[int] = field(default_factory=list)


@dataclass
class Unit:
    """판정 단위: 문단 하나 또는 짧은 문단 여러 개를 묶은 것."""
    idx: int
    chapter: int
    paragraphs: list[int]
    start: int
    end: int
    text: str
    sentences: list[Sentence]

    @property
    def chars(self) -> int:
        return len(re.sub(r"\s", "", self.text))


@dataclass
class Segmented:
    chapters: list[Chapter]
    paragraphs: list[Paragraph]
    sentences: list[Sentence]
    units: list[Unit]


def _kiwi():
    from .nlp import get_kiwi
    return get_kiwi()


# 야문 번역기가 결과 맨 위에 붙이는 안내 묶음 — 원작 본문이 아니라 AI가 만든 요약이므로 판정에서 뺀다
META_BLOCKS = (("[작품 소개]", "[소개 끝]"), ("[간략 요약]", "[요약 끝]"))


def _meta_ranges(text: str) -> list[tuple[int, int]]:
    """번역기/클린리더의 독립된 표시 줄과 맞춘다. 경계가 완전할 때만 제외."""
    markers = {head: tail for head, tail in META_BLOCKS}
    pattern = re.compile(r"^[ \t]*(\[작품 소개\]|\[간략 요약\]|\[소개 끝\]|\[요약 끝\])[ \t]*$", re.M)
    limit = max(20000, len(text) // 20)
    out = []
    head = None
    for m in pattern.finditer(text, 0, min(len(text), limit + 40000)):
        key = m.group(1)
        if key in markers:
            head = (m.start(), markers[key]) if m.start() < limit else None
        elif head:
            a, tail = head
            if key == tail and m.end() - a <= 40000 and text.count("\n", a, m.end()) <= 400:
                out.append((a, m.end()))
            head = None
    return out


def prepare_spans(text: str):
    """본문의 문단 구분 방식은 소개·요약의 줄 수와 무관하게 결정한다."""
    body_ranges = []
    spans = []
    pos = 0
    for a, b in _meta_ranges(text) + [(len(text), len(text))]:
        if pos < a:
            body_ranges.append((pos, a))
            spans.extend((pos + x, pos + y, False) for x, y in split_paragraphs(text[pos:a]))
        if a < b:
            spans.extend((a + x, a + y, True) for x, y in split_paragraphs(text[a:b]))
        pos = b
    return spans, body_ranges


def is_chapter_title(line: str) -> bool:
    if "\n" in line.strip():
        # 여러 줄이면 장식 줄을 뺀 나머지가 제목 한 줄일 때만 제목
        rest = [x for x in line.strip().split("\n") if x.strip() and not DECOR_RE.match(x)]
        return len(rest) == 1 and is_chapter_title(rest[0])
    s = line.strip()
    if not s or len(s) > 80:          # 한중 병기 제목(예: 제12장 미인계(第0012章 美人計))도 들어가게
        return False
    if s.endswith(("다.", "요.", "까?", "다!", "。")):
        return False
    return bool(CHAPTER_RE.match(s))


DECOR_RE = re.compile(r"^[\s\-─━┈┄┅┉═=~*·•＊◆◇■□○●☆★#_♡♥※]+$")


def _split_title_lines(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """문단 안에 빈 줄 없이 붙어 있는 회차 제목을 본문과 떼어 낸다.
    제목으로 보는 줄: 문단의 첫 내용 줄이거나, 바로 앞 줄이 장식 줄(┈┈┈, ─── 등)인 줄.
    (본문 중간의 '3. …' 같은 줄을 제목으로 오인하지 않도록 이 두 경우만 본다)
    제목 위아래의 장식 줄은 제목 쪽에 붙여 판정 구간에서 빠지게 한다."""
    out = []
    for a, b in spans:
        if text.find("\n", a, b) == -1:
            out.append((a, b))
            continue
        lines, pos = [], a                     # (시작, 끝, 종류) 종류: t=제목, d=장식/빈 줄, x=본문
        while pos <= b:
            nl = text.find("\n", pos, b)
            end = b if nl == -1 else nl
            ln = text[pos:end]
            if not ln.strip() or DECOR_RE.match(ln):
                kind = "d"
            else:
                prev = next((k for _, _, k in reversed(lines) if True), None)
                first_content = all(k == "d" for _, _, k in lines)
                kind = "t" if (first_content or prev == "d") and is_chapter_title(ln) else "x"
            lines.append((pos, end, kind))
            if nl == -1:
                break
            pos = nl + 1
        if not any(k == "t" for _, _, k in lines):
            out.append((a, b))
            continue
        # 장식 줄은 바로 옆 제목에 붙이고, 연속된 같은 종류끼리 묶어 문단으로 낸다
        kinds = [k for _, _, k in lines]
        for i, k in enumerate(kinds):
            if k == "d":
                near_t = (i > 0 and kinds[i - 1] in ("t", "td")) or (i + 1 < len(kinds) and kinds[i + 1] == "t")
                kinds[i] = "td" if near_t else "x"
        groups, cur = [], None
        for (s0, e0, _), k in zip(lines, kinds):
            g = "t" if k in ("t", "td") else "x"
            if cur and cur[2] == g and not (g == "t" and k == "t" and any(kk == "t" for kk in cur[3])):
                cur[1] = e0
                cur[3].append(k)
            else:
                cur = [s0, e0, g, [k]]
                groups.append(cur)
        for s0, e0, _, _ in groups:
            seg = text[s0:e0]
            if seg.strip():
                lead = len(seg) - len(seg.lstrip())
                trail = len(seg) - len(seg.rstrip())
                out.append((s0 + lead, e0 - trail))
    return out


def split_paragraphs(text: str) -> list[tuple[int, int]]:
    """빈 줄이 있으면 빈 줄로, 없으면 줄 단위로 문단을 나눈다."""
    blank = len(re.findall(r"\n[ \t]*\n", text))
    lines = text.count("\n") + 1
    spans: list[tuple[int, int]] = []
    if blank >= max(3, lines // 20):
        pat = re.compile(r"\n[ \t]*\n+")
    else:
        pat = re.compile(r"\n+")
    pos = 0
    for m in pat.finditer(text):
        if text[pos:m.start()].strip():
            spans.append((pos, m.start()))
        pos = m.end()
    if text[pos:].strip():
        spans.append((pos, len(text)))
    # 앞뒤 공백 잘라 위치 보정
    out = []
    for a, b in spans:
        seg = text[a:b]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        out.append((a + lead, b - trail))
    return _split_title_lines(text, out)


_TAGS: dict = {}


def compact_tokens(toks, text: str | None = None) -> tuple:
    """형태소 결과에서 문체 분석에 필요한 것만 남긴다(긴 소설의 메모리 절약).
    toks: (형태, 품사[, 문단 안 시작 위치]) 목록, text: 그 위치의 기준 글(띄어쓰기 확인용)
    돌려주는 값: (품사열, 종결 형태, 그/그녀 수, 의존명사 수, 그중 앞이 띄어진 수,
                  보조용언 수, 그중 앞이 띄어진 수, 쉼표 수, 쉼표 바로 앞 품사들)"""
    tags = tuple(t[1] for t in toks)
    tags = _TAGS.setdefault(tags, tags)
    end = ""
    for i in range(len(toks) - 1, -1, -1):
        if toks[i][1] == "EF":
            j = i
            while j > 0 and toks[j - 1][1] == "EP":
                j -= 1
            end = "+".join(t[0] for t in toks[j:i + 1])
            break
    pron = sum(1 for t in toks if t[1] == "NP" and t[0] in ("그", "그녀"))
    nnb = nnb_sp = vx = vx_sp = 0
    comma_prev = []
    for i, t in enumerate(toks):
        if t[1] in ("NNB", "VX") and i > 0 and text is not None and len(t) > 2:
            st = t[2]
            spaced = st > 0 and st <= len(text) and text[st - 1].isspace()
            if t[1] == "NNB":
                nnb += 1
                nnb_sp += spaced
            else:
                vx += 1
                vx_sp += spaced
        if t[1] == "SP" and t[0] == "," and i > 0:
            comma_prev.append(toks[i - 1][1])
    return (tags, end, pron, nnb, nnb_sp, vx, vx_sp, len(comma_prev), tuple(comma_prev))


BATCH = 2000      # 한 번에 형태소 분석기로 넘기는 문단 수(메모리를 일정하게 유지)


def _batch_sentences(text, para_spans, progress=None) -> dict:
    """문단을 묶음으로 한꺼번에 넘겨 문장 나누기와 형태소 분석을 같이 한다.
    분석기가 여러 CPU 코어로 나눠 처리하고, 결과는 (형태, 품사)만 추려 메모리를 아낀다.
    돌려주는 값: {문단 순번: ([(시작, 끝, 문장)], [[(형태, 품사)], ...])}"""
    idx = [k for k, (a, b) in enumerate(para_spans) if not is_chapter_title(text[a:b])]
    out: dict = {}
    try:
        kiwi = _kiwi()
        for c in range(0, len(idx), BATCH):
            chunk = idx[c:c + BATCH]
            if progress is not None:
                a0, b0 = para_spans[chunk[0]]
                progress(c, len(idx), text[a0:b0])
            texts = [text[para_spans[k][0]:para_spans[k][1]] for k in chunk]
            ptext_of = dict(zip(chunk, texts))
            for k, sents in zip(chunk, kiwi.split_into_sents(texts, return_tokens=True)):
                base = para_spans[k][0]
                spans, toks = [], []
                for s in sents:
                    if s.text.strip():
                        spans.append((base + s.start, base + s.end, s.text))
                        toks.append(compact_tokens([(t.form, t.tag, t.start) for t in (s.tokens or [])],
                                                   ptext_of[k]))
                out[k] = (spans, toks)
    except Exception as e:      # 진행 보고(중지)는 그대로 올려 보내고, 분석기 오류만 예전 방식으로 대신한다
        if type(e).__name__ == "Stopped":
            raise
        return out
    return out


def _sentence_spans(text: str, base: int, quick: bool = False) -> list[tuple[int, int, str]]:
    try:
        if quick:
            raise ValueError("빠른 나누기")
        sents = _kiwi().split_into_sents(text)
        return [(base + s.start, base + s.end, s.text) for s in sents if s.text.strip()]
    except Exception:
        out, pos = [], 0
        for m in re.finditer(r"(?<=[.!?…。])\s+", text):
            if text[pos:m.start()].strip():
                out.append((base + pos, base + m.start(), text[pos:m.start()]))
            pos = m.end()
        if text[pos:].strip():
            out.append((base + pos, base + len(text), text[pos:]))
        return out


def _mark_dialogue(text: str, spans: list[tuple[int, int, str]], base: int) -> list[bool]:
    """따옴표가 열린 상태인지 글자 단위로 추적해 문장이 대사 안인지 정한다."""
    inside = [False] * (len(text) + 1)
    pairs = {'"': '"', "'": "'", "「": "」", "『": "』", "“": "”", "‘": "’"}
    stack: list[str] = []
    for i, ch in enumerate(text):
        if stack and ch == pairs[stack[-1]] and not (ch == "'" and i > 0 and text[i - 1].isalnum()):
            stack.pop()
            inside[i] = True
            continue
        if ch in pairs and not (ch == "'" and i > 0 and text[i - 1].isalnum()):
            if ch in ('"', "'") and stack and stack[-1] == ch:
                stack.pop()
            else:
                stack.append(ch)
            inside[i] = True
            continue
        inside[i] = bool(stack)
    res = []
    for a, b, s in spans:
        seg = inside[a - base:b - base]
        res.append(sum(seg) > 0.6 * max(1, len(seg)))
    return res


def segment(text: str, min_unit_chars: int = 300, progress=None, quick: bool = False, prepared=None) -> Segmented:
    """progress(완료 문단 수, 전체 문단 수, 지금 문단 글): 큰 글에서 진행 표시와 중지 확인에 쓴다.
    progress가 예외를 내면(중지) 그대로 위로 올라가 나누기를 멈춘다."""
    chapters: list[Chapter] = []
    paragraphs: list[Paragraph] = []
    sentences: list[Sentence] = []

    cur_ch = Chapter(0, "(머리)", 0, 0)
    chapters.append(cur_ch)
    prepared = prepare_spans(text) if prepared is None else prepared
    para_spans = [(a, b) for a, b, _ in prepared[0]]
    # quick: 한국어가 아닌 글 등 판정하지 않을 글 — 형태소 분석 없이 문장부호로만 나눈다(화면 표시용)
    meta = {i for i, (_, _, excluded) in enumerate(prepared[0]) if excluded}
    analyzed = {} if quick else _batch_sentences(text, [sp if i not in meta else (sp[0], sp[0]) for i, sp in enumerate(para_spans)], progress)
    for k, (a, b) in enumerate(para_spans):
        ptext = text[a:b]
        if k not in meta and is_chapter_title(ptext):
            cur_ch.end = a
            title = " ".join(x.strip() for x in ptext.split("\n") if x.strip() and not DECOR_RE.match(x))
            cur_ch = Chapter(len(chapters), title or ptext.strip(), a, a)
            chapters.append(cur_ch)
            continue
        p = Paragraph(len(paragraphs), a, b, ptext, cur_ch.idx)
        if k in meta:
            p.excluded = True
            paragraphs.append(p)
            cur_ch.paragraphs.append(p.idx)
            continue
        spans, toks = analyzed.get(k) or (_sentence_spans(ptext, a, quick), None)
        flags = _mark_dialogue(ptext, spans, a)
        for i, ((sa, sb, st), dlg) in enumerate(zip(spans, flags)):
            s = Sentence(sa, sb, st, dlg, p.idx, toks[i] if toks else None)
            p.sentences.append(s)
            sentences.append(s)
        paragraphs.append(p)
        cur_ch.paragraphs.append(p.idx)
    cur_ch.end = len(text)
    if not chapters[0].paragraphs and len(chapters) > 1:
        chapters.pop(0)
        for i, c in enumerate(chapters):
            for pi in c.paragraphs:
                paragraphs[pi].chapter = i
            c.idx = i

    # 판정 단위: 같은 회차 안에서 짧은 문단을 이어 최소 길이 이상으로
    units: list[Unit] = []
    for ch in chapters:
        buf: list[int] = []

        def flush():
            if not buf:
                return
            ps = [paragraphs[i] for i in buf]
            units.append(Unit(len(units), ch.idx, list(buf), ps[0].start, ps[-1].end,
                              "\n".join(p.text for p in ps),
                              [s for p in ps for s in p.sentences]))
            buf.clear()

        for pi in ch.paragraphs:
            if paragraphs[pi].excluded:
                continue
            buf.append(pi)
            if sum(len(re.sub(r"\s", "", paragraphs[i].text)) for i in buf) >= min_unit_chars:
                flush()
        # 남은 짧은 꼬리는 앞 단위에 붙인다
        if buf and units and units[-1].chapter == ch.idx:
            last = units.pop()
            ps = [paragraphs[i] for i in last.paragraphs + buf]
            units.append(Unit(last.idx, ch.idx, [p.idx for p in ps], ps[0].start, ps[-1].end,
                              "\n".join(p.text for p in ps), [s for p in ps for s in p.sentences]))
            buf.clear()
        flush()
    return Segmented(chapters, paragraphs, sentences, units)
