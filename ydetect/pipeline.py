"""분석 파이프라인: 읽기 → 구간 나누기 → 신호 → 결합 → 판정·이유 → 결과(dict, JSON 저장용).

화면 없이도 돌아간다. 화면·보고서·검증 모드는 이 결과 dict만 읽는다.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import time
from dataclasses import dataclass

from . import __version__
from .combine import (LABELS, Profile, VERDICT_KO, aggregate, change_points, reasons,
                      score_unit, sigmoid, verdict)
from .reader import Document, read_document
from .segment import segment, prepare_spans
from .signals import ngram as ngram_sig
from .signals import stylometry
from .signals.patterns import PatternDictionary, pattern_info, scan

RESULT_SCHEMA = 1


_RE_HAN = re.compile("[\uac00-\ud7a3\u3131-\u318e\u1100-\u11ff\ua960-\ua97f\ud7b0-\ud7ff]")
_RE_LAT = re.compile("[A-Za-z]")
_RE_CJK = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_RE_KANA = re.compile("[\u3040-\u30ff\uff66-\uff9f]")


def _count(rx, text: str) -> int:
    return rx.subn("", text)[1]


def is_korean(text: str, min_ratio: float = 0.6) -> tuple[bool, float]:
    """글자(한글·한자·가나·라틴) 중 한글 비율. 한국어 전용 판정기이므로 낮으면 판정하지 않는다."""
    # 정규식으로 한 번에 센다(글자 하나씩 도는 것보다 훨씬 빠름, 결과는 같음)
    han = _count(_RE_HAN, text)
    lat = _count(_RE_LAT, text)
    cjk = _count(_RE_CJK, text)
    kana = _count(_RE_KANA, text)
    tot = han + lat / 3 + cjk + kana          # 라틴 글자는 3자를 한 음절 정도로 셈
    if tot == 0:
        return False, 0.0
    r = han / tot
    return r >= min_ratio, r
ROOT = os.path.dirname(os.path.dirname(__file__))


@dataclass
class Options:
    sensitivity: str = "normal"          # strict / normal / lenient
    translation_mode: bool = False       # 번역 소설: 번역투를 AI 점수에서 뺌
    profile_path: str = os.path.join(ROOT, "profiles", "default_prior.json")
    ngram_path: str | None = None
    signals: tuple = ("C", "F", "A", "B", "D", "E")
    min_unit_chars: int | None = None


def _close_stages(stage_sec: dict, cur: dict) -> dict:
    if cur["stage"]:
        stage_sec[cur["stage"]] = stage_sec.get(cur["stage"], 0) + time.time() - cur["t"]
    return {k: round(v, 2) for k, v in stage_sec.items()}


def _snip(text: str, n: int = 90) -> str:
    """진행 화면의 '지금 읽는 부분'에 보여 줄 짧은 글(줄바꿈 정리)."""
    t = " ".join(text.split())
    return t[:n] + ("…" if len(t) > n else "")


class Analyzer:
    def __init__(self, opts: Options | None = None, lm_provider=None):
        self.opts = opts or Options()
        self.profile = Profile.load(self.opts.profile_path)
        if self.opts.min_unit_chars:
            self.profile.data["min_unit_chars"] = self.opts.min_unit_chars
        self.pdict = PatternDictionary()
        self.lm = lm_provider
        self.ngram = None
        self.fiction_review = (os.path.abspath(self.opts.profile_path) == os.path.abspath(Options().profile_path)
                               and not self.opts.min_unit_chars and lm_provider is None
                               and not self.opts.ngram_path and set(self.opts.signals) == set(Options().signals))
        p = self.opts.ngram_path or ngram_sig.default_model_path(os.path.join(ROOT, "profiles"))
        if "E" in self.opts.signals and os.path.exists(p):
            self.ngram = ngram_sig.CharTrigramLM.load(p)

    # ---- 신호 계산 -------------------------------------------------------
    def unit_features(self, doc: Document, seg, progress=None) -> tuple[list[dict], object]:
        """progress(비율, 단계, 현재 구간, 전체 구간[, 지금 읽는 글]): 문체(C)·언어모델(A·B·D)이 구간마다 오래 걸리는 부분."""
        rep = progress or (lambda *a: None)
        use_lm = self.lm is not None and ({"A", "B", "D"} & set(self.opts.signals))
        c_end = 0.45 if use_lm else 0.85                 # 진행 막대에서 각 단계가 차지하는 몫
        feats = [dict() for _ in seg.units]
        pres = None
        if "C" in self.opts.signals:
            for f, c in zip(feats, stylometry.compute(
                    seg, lambda x, k=0, n=0: rep(0.05 + x * (c_end - 0.05), "style", k, n,
                                                 _snip(seg.units[k - 1].text) if 0 < k <= len(seg.units) else ""))):
                f.update(c)
        rep(c_end, "pattern", 0, len(seg.units))
        if "F" in self.opts.signals:
            # 번역투 흔적은 늘 재 두고, 번역 소설 설정이면 점수에서만 뺀다(neutral) — 두 관점 점수를 함께 내기 위해
            pres = scan(seg, self.pdict, False)
            for f, c in zip(feats, pres.unit_features):
                f.update(c)
        rep(c_end + 0.03, "pattern", len(seg.units), len(seg.units))
        if use_lm:
            from .signals import lm as lm_sig
            n = max(1, len(seg.units))
            for k, (f, u) in enumerate(zip(feats, seg.units), 1):
                bounds = [(s.start - u.start, s.end - u.start) for s in u.sentences]
                f.update(lm_sig.compute_unit(self.lm, u.text, bounds))
                rep(c_end + 0.03 + (0.85 - c_end - 0.03) * k / n, "lm", k, n, _snip(u.text))
        if self.ngram is not None:
            for f, u in zip(feats, seg.units):
                f.update(ngram_sig.compute_unit(self.ngram, u.text, [s.text for s in u.sentences]))
        return feats, pres

    # ---- 전체 분석 -------------------------------------------------------
    def analyze_document(self, doc: Document, progress=None) -> dict:
        t0 = time.time()
        outer = progress or (lambda *a: None)
        stage_sec: dict = {}
        cur = {"stage": None, "t": t0}

        def rep(x, stage="", *a):
            # 단계가 바뀔 때마다 걸린 시간을 적어 둔다(결과 화면의 판독 시간 말풍선용)
            if stage and stage != cur["stage"]:
                now = time.time()
                if cur["stage"]:
                    stage_sec[cur["stage"]] = stage_sec.get(cur["stage"], 0) + now - cur["t"]
                cur["stage"], cur["t"] = stage, now
            return outer(x, stage, *a)
        rep(0.0, "read")
        prepared = prepare_spans(doc.text)
        ranges = prepared[1]
        body = doc.text if ranges == [(0, len(doc.text))] else "\n".join(doc.text[a:b] for a, b in ranges)
        lang_ok, hangul_ratio = is_korean(body)
        rep(0.02, "segment", 0, 0, _snip(doc.text))
        # 한국어가 아니면 형태소 분석·문체·흔적 계산을 건너뛴다(판정하지 않으므로). 문서 보기용으로만 나눈다.
        seg = segment(doc.text, self.profile.data.get("min_unit_chars", 300),
                      lambda k, n, t: rep(0.02 + 0.03 * k / max(1, n), "segment", 0, 0, _snip(t)),
                      quick=not lang_ok, prepared=prepared)
        rep(0.05, "segment", 0, len(seg.units))
        if lang_ok:
            feats, pres = self.unit_features(doc, seg, rep)
        else:
            feats, pres = [dict() for _ in seg.units], None
        rep(0.88, "verdict", len(seg.units), len(seg.units))
        sens = self.opts.sensitivity

        units_out = []
        scores = []
        alt_units = []          # 번역 소설 설정일 때: 번역 문체를 빼지 않고 본 점수(AI 번역·교정 여부 참고용)
        neutral = tuple(self.profile.data.get("translation_neutral", [])) if self.opts.translation_mode else ()
        n_units = max(1, len(seg.units))
        excluded = {"translationese"} if self.opts.translation_mode else set()
        for k, (u, f) in enumerate(zip(seg.units, feats)):
            if k % 100 == 0:
                rep(0.88 + 0.009 * k / n_units, "verdict", len(seg.units), len(seg.units))
            us = score_unit(f, self.profile, neutral)
            scores.append(us)
            v = verdict(us.prob, u.chars, self.profile, sens, us)
            if not lang_ok or not is_korean(u.text)[0]:
                v = "unknown"
            # 표시 숫자도 판정과 맞춘다: 독립 증거 없이 문체 수치만 높으면 기준 아래로 낮춤
            th = self.profile.thresholds(sens)
            raw = us.prob
            if v == "human" and us.prob >= th["mixed"]:
                us.prob = min(us.prob, round(th["mixed"] * 0.75, 3))
                us.gated = True
            elif v == "mixed" and us.prob >= th["ai"]:
                us.prob = min(us.prob, round((th["mixed"] + th["ai"]) / 2, 3))
                us.gated = True
            if neutral:
                ua = score_unit(f, self.profile, ())
                va = "unknown" if v == "unknown" else verdict(ua.prob, u.chars, self.profile, sens, ua)
                alt_raw = ua.prob
                if va == "human" and ua.prob >= th["mixed"]:
                    ua.prob = min(ua.prob, round(th["mixed"] * 0.75, 3))
                elif va == "mixed" and ua.prob >= th["ai"]:
                    ua.prob = min(ua.prob, round((th["mixed"] + th["ai"]) / 2, 3))
                alt_units.append({"chars": u.chars, "prob": ua.prob, "raw_prob": alt_raw, "verdict": va})
            units_out.append({
                "index": u.idx, "chapter": u.chapter, "paragraphs": u.paragraphs,
                "start": doc.to_original(u.start), "end": doc.to_original(u.end),
                "chars": u.chars, "prob": us.prob, "raw_prob": raw, "verdict": v,
                "direct": us.direct, "features": f,
                "contributions": us.contributions, "families": us.families,
            })

        # 이유: 이웃 단위와 비교
        probs = [u["prob"] for u in units_out]
        hits_by_para: dict[int, list] = {}
        if pres:
            for h in pres.hits:
                hits_by_para.setdefault(h.para, []).append(h)
        for i, (u, us) in enumerate(zip(units_out, scores)):
            nb = [probs[j] for j in (i - 1, i + 1) if 0 <= j < len(probs) and units_out[j]["verdict"] != "unknown"]
            delta = (u["prob"] - sum(nb) / len(nb)) if nb and u["verdict"] != "unknown" else None
            names = [pattern_info(self.pdict, h.pid).name
                     for p in u["paragraphs"] for h in hits_by_para.get(p, []) if h.counted
                     and pattern_info(self.pdict, h.pid).category not in excluded | {"human"}]
            u["reasons"] = reasons(us, u["features"], self.profile, names, delta) if u["verdict"] != "unknown" else ["판독 가능한 한국어 구간의 길이·조건을 충족하지 못했습니다."]

        review_ranges = []
        has_direct = bool(pres and pres.direct_evidence) and lang_ok
        doc_sum = aggregate(units_out, self.profile, sens, has_direct)
        if alt_units and lang_ok:
            alt = aggregate(alt_units, self.profile, sens, has_direct)
            if self.fiction_review and self.ngram is None:
                from .fiction_review import review
                review(doc, seg, units_out, alt, self.profile, sens, rep, legacy_units=alt_units, local=False)
                doc_sum["alt_score_model"] = alt.get("score_model")
            doc_sum["alt_rate"] = alt.get("ai_rate")          # 번역 문체까지 포함해 본 의심도
            doc_sum["alt_verdict"] = alt.get("verdict")
        elif lang_ok and self.fiction_review and self.ngram is None:
            from .fiction_review import review
            review_ranges = review(doc, seg, units_out, doc_sum, self.profile, sens, rep)
        if not lang_ok:
            # 완전히 제외된 소개/요약은 외국어가 아니라 판독할 본문이 없는 경우이다.
            no_body = not body.strip() and any(excluded for _, _, excluded in prepared[0])
            doc_sum = {"prob": None, "verdict": "unknown" if no_body else "not_korean", "share_ai": 0.0, "share_mixed": 0.0, "coverage": 0.0, "share_unknown": 1.0}
            if no_body:
                doc_sum["reason"] = "no_body"
        rep(0.985, "verdict", len(seg.units), len(seg.units))
        cps = []
        start = 0
        for i, u in enumerate(units_out + [{"verdict": "unknown"}]):
            if u["verdict"] == "unknown":
                cps.extend(start + k for k in change_points(probs[start:i]))
                start = i + 1

        rep(0.99, "verdict", len(seg.units), len(seg.units))
        # 문장별 참고 점수(색칠용): 단위 점수 + 그 문장 흔적
        sent_out = []
        unit_of_para = {p: u for u in units_out for p in u["paragraphs"]}
        hits_by_sent: dict[int, list] = {}
        if pres:
            for h in pres.hits:
                hits_by_sent.setdefault(h.sent_index, []).append(h)
        for si, s in enumerate(seg.sentences):
            u = unit_of_para.get(s.para)
            base = u["prob"] if u else 0.5
            lg = math.log(base / (1 - base)) if 0 < base < 1 else (6 if base >= 1 else -6)
            adj = 0.0
            for h in hits_by_sent.get(si, []):
                cat = pattern_info(self.pdict, h.pid).category
                if h.counted and cat not in excluded:
                    adj += (-0.6 if cat == "human" else 0.6) * min(h.weight, 3.0)
            sent_out.append({"index": si, "para": s.para, "dialogue": s.dialogue,
                             "start": doc.to_original(s.start), "end": doc.to_original(s.end),
                             "prob": sigmoid(lg + adj) if u and u["verdict"] != "unknown" else None})

        rep(0.995, "verdict", len(seg.units), len(seg.units))
        # 흔적 목록(범주·횟수·영향·예시)
        traces = []
        cat_weight: dict[str, float] = {}
        if pres:
            groups: dict[str, list] = {}
            for h in pres.hits:
                groups.setdefault(h.pid, []).append(h)
            total_w = sum(h.weight for h in pres.hits if h.counted
                          and pattern_info(self.pdict, h.pid).category not in excluded | {"human"}) or 1
            for pid, hs in groups.items():
                pi = pattern_info(self.pdict, pid)
                w = sum(h.weight for h in hs if h.counted)
                if pi.category in excluded:
                    w = 0.0
                if pi.category != "human" and pi.category not in excluded:
                    cat_weight[pi.category] = cat_weight.get(pi.category, 0) + w
                traces.append({
                    "id": pid, "name": pi.name, "category": pi.category,
                    "category_ko": self.pdict.categories.get(pi.category, pi.category),
                    "severity": pi.severity, "explain": pi.explain, "source": pi.source,
                    "count": len(hs), "counted": sum(1 for h in hs if h.counted),
                    "influence": (w / total_w) if pi.category != "human" else 0.0,
                    "excluded": pi.category in excluded,
                    "per_k": pres.per_pattern.get(pid, {}).get("per_k", 0.0),
                    "human_per_k": pi.human_per_k,
                    "examples": [{"para": h.para, "start": doc.to_original(h.start),
                                  "end": doc.to_original(h.end), "text": h.text} for h in hs[:30]],
                })
            traces.sort(key=lambda t: (t["category"] == "human", -t["influence"], -t["count"]))
        cw_tot = sum(cat_weight.values()) or 1

        # 신호별 문서 평균(요약 막대용)
        sig_bars = {}
        for name in self.profile.data["features"]:
            vals = [(u["contributions"].get(name), u["chars"]) for u in units_out if u["verdict"] != "unknown" and name in u["contributions"]]
            if vals:
                tot = sum(c for _, c in vals) or 1
                sig_bars[name] = sum(v * c for v, c in vals) / tot

        rep(1.0, "verdict", len(seg.units), len(seg.units))
        # 문장 단위 집계(화면 요약용): 의심 문장 = 판정이 AI·혼합인 구간 안에서 참고 점수가 높은 문장
        sus_units = {p for u in units_out if u["verdict"] in ("ai", "mixed") for p in u["paragraphs"]}
        n_sent = sum(1 for s in sent_out if s["prob"] is not None)
        review_by_para = {}
        for h in review_ranges:
            for pi in h["paragraphs"]:
                review_by_para.setdefault(pi, []).append(h)
        n_sus = sum(1 for s in sent_out if s["prob"] is not None and
                    ((s["para"] in sus_units and s["prob"] >= 0.6) or
                     any(h["start"] < s["end"] and h["end"] > s["start"] for h in review_by_para.get(s["para"], ()))))
        body_chars = sum(len(re.sub(r"\s", "", p.text)) for p in seg.paragraphs if not p.excluded)
        excluded_chars = sum(len(re.sub(r"\s", "", p.text)) for p in seg.paragraphs if p.excluded)
        return {
            "schema": RESULT_SCHEMA,
            "app_version": __version__,
            "file": os.path.basename(doc.path),
            "sha1": hashlib.sha1(doc.original.encode("utf-8", "replace")).hexdigest(),
            "encoding": doc.encoding,
            "profile": self.profile.pid, "profile_calibrated": bool(self.profile.data.get("calibrated")),
            "patterns_version": self.pdict.version,
            "lm": getattr(self.lm, "name", None), "ngram": self.ngram is not None,
            "options": {"sensitivity": sens, "translation_mode": self.opts.translation_mode},
            "thresholds": self.profile.thresholds(sens),
            "language": {"korean": lang_ok, "hangul_ratio": round(hangul_ratio, 3)},
            "stats": {"chars": len(re.sub(r"\s", "", doc.text)), "paragraphs": len(seg.paragraphs), "body_chars": body_chars, "excluded_chars": excluded_chars,
                      "sentences": len(seg.sentences), "chapters": len(seg.chapters),
                      "units": len(seg.units), "invisible_removed": doc.removed_invisible,
                      "suspicious_sentences": n_sus, "judged_sentences": n_sent,
                      "trace_hits": sum(t["count"] for t in traces if t["category"] != "human"),
                      "human_signals": sum(t["count"] for t in traces if t["category"] == "human"),
                      # 길이와 상관없이 비교할 수 있게 1000자당 빈도와 사람 소설 평균을 함께 둔다
                      "trace_per_k": round(sum(t["count"] for t in traces if t["category"] != "human")
                                           * 1000 / max(1, body_chars), 2),
                      "trace_base_per_k": round(sum(p.human_per_k for p in self.pdict.patterns
                                                    if p.category != "human"), 2),
                      "seconds": round(time.time() - t0, 2),
                      "stage_seconds": _close_stages(stage_sec, cur)},
            "summary": {**doc_sum, "verdict_ko": "판정 불가(본문 없음)" if doc_sum.get("reason") == "no_body" else VERDICT_KO[doc_sum["verdict"]],
                        "direct_evidence": len(pres.direct_evidence) if pres else 0,
                        "change_points": cps,
                        "signal_contributions": sig_bars,
                        "categories": {c: {"name": self.pdict.categories[c], "share": w / cw_tot,
                                           "count": sum(t["count"] for t in traces if t["category"] == c)}
                                       for c, w in sorted(cat_weight.items(), key=lambda x: -x[1])}},
            "chapters": [{"index": c.idx, "title": c.title,
                          "units": [u["index"] for u in units_out if u["chapter"] == c.idx]}
                         for c in seg.chapters],
            "paragraphs": [{"index": p.idx, "start": doc.to_original(p.start),
                            "end": doc.to_original(p.end), "chapter": p.chapter,
                            **({"excluded": True} if p.excluded else {})} for p in seg.paragraphs],
            "units": units_out,
            "review_ranges": review_ranges,
            "sentences": sent_out,
            "traces": traces,
            "marks": [{"start": doc.to_original(h.start), "end": doc.to_original(h.end),
                       "category": pattern_info(self.pdict, h.pid).category,
                       "name": pattern_info(self.pdict, h.pid).name} for h in (pres.hits if pres else [])],
            "labels": LABELS,
        }

    def analyze_file(self, path: str, progress=None, encoding="auto") -> tuple[dict, Document]:
        doc = read_document(path, encoding=encoding)
        return self.analyze_document(doc, progress), doc

