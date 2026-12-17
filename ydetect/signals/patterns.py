"""F 신호: 흔적 패턴 사전으로 문장 형태를 판단한다.

판단 규칙(문장 형태별):
  1) 적용 조건(context): 서술/대사/본문 밖을 구분한다. 챗봇 말투라도 대사 안이면
     인물의 말일 수 있으므로 S1(직접 증거)로 세지 않는다.
  2) 위치(position): 문장 끝 패턴(정리문 등)은 문장 끝에서만, 문단의 마지막 문장이면
     가중치를 높인다(정리하며 맺는 습관). 문두 패턴은 문장 첫머리에서만.
  3) 심각도: S1 한 번이면 직접 증거. S2는 사람 소설 평균 빈도(human_per_k)를 넘는
     만큼만 점수. S3는 같은 문단에 다른 범주 흔적이 2개 이상 겹칠 때만 점수.
  4) 사람 신호(human)는 감점 요인으로 따로 모은다.
  5) '번역 소설' 설정이면 번역투 범주는 AI 점수에서 뺀다(표시는 함).
  6) 같은 문장에서 같은 패턴은 한 번만 센다.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from ..segment import Segmented, Sentence

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "patterns_ko.json")
SEV_WEIGHT = {"S1": 3.0, "S2": 1.0, "S3": 0.5}
PARA_END_BOOST = 1.5
TRIAD_RE = re.compile(r"[가-힣]{2,10}(?:과|와|,)\s*[가-힣]{2,10},\s*그리고\s*[가-힣]{2,10}")


@dataclass
class Pattern:
    id: str
    name: str
    category: str
    severity: str
    context: str
    regex: re.Pattern
    human_per_k: float
    explain: str
    source: str = ""
    position: str = "any"


@dataclass
class Hit:
    pid: str
    sent_index: int          # 전체 문장 번호
    para: int
    start: int               # 분석 사본 기준 위치
    end: int
    text: str
    weight: float
    counted: bool = True     # S3 겹침 조건 등을 통과했는지


@dataclass
class PatternResult:
    hits: list[Hit] = field(default_factory=list)
    unit_features: list[dict] = field(default_factory=list)
    per_pattern: dict = field(default_factory=dict)       # pid → {count, excess}
    direct_evidence: list[Hit] = field(default_factory=list)


class PatternDictionary:
    def __init__(self, path: str = DATA, extra_paths: list[str] | None = None):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self.categories: dict = raw["categories"]
        self.version = raw.get("version", "?")
        items = list(raw["patterns"])
        for p in extra_paths or []:          # 사용자 사전(나중 기능)
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    items += json.load(f).get("patterns", [])
        self.patterns: list[Pattern] = []
        for it in items:
            if it.get("disabled"):
                continue
            self.patterns.append(Pattern(
                id=it["id"], name=it["name"], category=it["category"], severity=it["severity"],
                context=it.get("context", "any"), regex=re.compile(it["regex"], re.MULTILINE),
                human_per_k=float(it.get("human_per_k", 0.0)), explain=it.get("explain", ""),
                source=it.get("source", ""), position=it.get("position", "any")))
        self.by_id = {p.id: p for p in self.patterns}


def _context_ok(p: Pattern, s: Sentence) -> bool:
    if p.context == "any":
        return True
    if p.context == "dialogue":
        return s.dialogue
    # narration / outside: 대사 안이면 제외
    return not s.dialogue


def scan(seg: Segmented, pdict: PatternDictionary, translation_mode: bool = False) -> PatternResult:
    res = PatternResult()
    last_in_para = {}
    for i, s in enumerate(seg.sentences):
        last_in_para[s.para] = i

    for si, s in enumerate(seg.sentences):
        txt = s.text.strip()
        for p in pdict.patterns:
            if not _context_ok(p, s):
                continue
            m = p.regex.search(txt)
            if not m:
                continue
            if p.position == "start" and m.start() > 2:
                continue
            w = SEV_WEIGHT[p.severity]
            if p.position == "end" and last_in_para.get(s.para) == si:
                w *= PARA_END_BOOST
            off = s.text.find(txt)
            a = s.start + off + m.start()
            h = Hit(p.id, si, s.para, a, a + (m.end() - m.start()), m.group(0), w)
            res.hits.append(h)
            if p.severity == "S1" and p.category in ("chatbot", "format"):
                res.direct_evidence.append(h)
        # 코드 규칙: 삼항 나열(A와 B, 그리고 C)
        if not s.dialogue:
            m = TRIAD_RE.search(txt)
            if m:
                a = s.start + s.text.find(txt) + m.start()
                res.hits.append(Hit("AI90", si, s.para, a, a + len(m.group(0)), m.group(0), 0.5))

    # S3 겹침 조건: 같은 문단에 다른 범주 흔적이 2개 이상
    cats_in_para: dict[int, set] = {}
    for h in res.hits:
        cat = _cat(pdict, h.pid)
        if cat != "human":
            cats_in_para.setdefault(h.para, set()).add(cat)
    for h in res.hits:
        sev = _sev(pdict, h.pid)
        if sev == "S3" and _cat(pdict, h.pid) != "human":
            others = cats_in_para.get(h.para, set()) - {_cat(pdict, h.pid)}
            h.counted = len(others) >= 2

    # 문서 전체 패턴별 빈도와 사람 평균 대비 초과분
    total_chars = max(1, sum(len(re.sub(r"\s", "", p.text)) for p in seg.paragraphs if not p.excluded))
    from collections import Counter as _C
    cnt = _C(h.pid for h in res.hits)
    for p in pdict.patterns + [_triad_pattern()]:
        c = cnt.get(p.id, 0)
        per_k = c * 1000 / total_chars
        res.per_pattern[p.id] = {"count": c, "per_k": per_k,
                                 "excess": max(0.0, per_k - p.human_per_k)}

    # 판정 단위별 특징값
    by_para: dict = {}
    for h in res.hits:
        by_para.setdefault(h.para, []).append(h)
    cat_of = {p.id: p.category for p in pdict.patterns}
    cat_of["AI90"] = "structure"
    expected_per_k = {}
    for cat in pdict.categories:
        expected_per_k[cat] = sum(pat.human_per_k * SEV_WEIGHT[pat.severity] for pat in pdict.patterns
                                  if pat.category == cat and pat.severity != "S1")
    for u in seg.units:
        uh = [h for pi in u.paragraphs for h in by_para.get(pi, ())]
        chars = max(1, u.chars)
        feat = {}
        for cat in pdict.categories:
            if cat == "human":
                continue
            score = sum(h.weight for h in uh if h.counted and cat_of.get(h.pid) == cat)
            # 사람 소설에서도 이 정도는 나온다는 기대값을 뺀다(S1 직접 증거는 기대값 0)
            expected = expected_per_k[cat] * chars / 1000
            if cat == "structure":
                expected += 0.05 * SEV_WEIGHT["S3"] * chars / 1000      # 세 개 나열 규칙
            score = max(0.0, score - expected)
            if translation_mode and cat == "translationese":
                feat[f"F_{cat}"] = 0.0
            else:
                feat[f"F_{cat}"] = score * 1000 / chars
        feat["F_human"] = sum(h.weight for h in uh if cat_of.get(h.pid) == "human") * 1000 / chars
        feat["F_direct"] = float(any(h in res.direct_evidence for h in uh))
        feat["F_triad"] = sum(1 for h in uh if h.pid == "AI90" and h.counted) * 1000 / chars   # 조건 통과분만
        res.unit_features.append(feat)
    return res


def _triad_pattern() -> Pattern:
    return Pattern("AI90", "\"A와 B, 그리고 C\" 세 개 나열", "structure", "S3", "narration",
                   TRIAD_RE, 0.05, "세 항목을 나란히 늘어놓는 틀입니다.", "Wikipedia: rule of three")


def _cat(pdict: PatternDictionary, pid: str) -> str:
    if pid == "AI90":
        return "structure"
    return pdict.by_id[pid].category


def _sev(pdict: PatternDictionary, pid: str) -> str:
    if pid == "AI90":
        return "S3"
    return pdict.by_id[pid].severity


def pattern_info(pdict: PatternDictionary, pid: str) -> Pattern:
    return _triad_pattern() if pid == "AI90" else pdict.by_id[pid]
