"""HTML 보고서(한 파일, 외부 파일 없음). 결과 dict와 원본 글만 읽는다.

구성: 요약(게이지·판정·사실 칩·신호 막대·흔적 범주 비중) / 흔적 목록 / 문서 보기 / 통계 지표.
'고치는 법'은 넣지 않는다(판독기가 회피법을 가르치지 않도록).
"""
from __future__ import annotations

import html
import json
import os

COLORS = {"chatbot": "#d6334f", "novel_cliche": "#8b5cf6", "translationese": "#ef6c3a",
          "ai_idiom": "#e0a100", "connective": "#14a3a0", "structure": "#2f86b4",
          "format": "#6b7280", "hedge": "#3c8a4a", "human": "#1f9d55"}
VERDICT_COLOR = {"ai": "#d63838", "mixed": "#e08a00", "uncertain": "#e08a00", "human": "#1f9d55", "unknown": "#888", "not_korean": "#888"}


def _e(s) -> str:
    return html.escape(str(s))


def _bg(prob: float) -> str:
    if prob >= 0.8:
        return "rgba(226,75,74,.22)"
    if prob >= 0.6:
        return "rgba(240,153,123,.22)"
    if prob >= 0.45:
        return "rgba(250,199,117,.25)"
    return "transparent"


def _doc_view(res: dict, original: str) -> str:
    marks = sorted((m["start"], m["end"], m["category"], m["name"]) for m in res.get("marks", []))
    if not marks:   # 예전 결과 파일 호환
        marks = sorted((ex["start"], ex["end"], t["category"], t["name"]) for t in res["traces"] for ex in t["examples"])
    import bisect
    starts = [m[0] for m in marks]
    unit_of_para = {p: u for u in res["units"] for p in u["paragraphs"]}
    review_by_para = {}
    for h in res.get("review_ranges", []):
        for pi in h["paragraphs"]:
            review_by_para.setdefault(pi, []).append(h)
    out = []
    for p in res["paragraphs"]:
        a, b = p["start"], p["end"]
        if p.get("excluded"):
            out.append(f'<div class="para" id="p{p["index"]}" style="opacity:.6"><span class="pb">제외</span><div class="pt">{_e(original[a:b])}</div></div>')
            continue
        u = unit_of_para.get(p["index"])
        prob = u["prob"] if u and u["verdict"] != "unknown" else 0.0
        hs = review_by_para.get(p["index"], [])
        def rt(x, y):
            pieces, pos = [], x
            for h in hs:
                lo, hi = max(pos,h["start"]), min(y,h["end"])
                if hi <= lo:
                    continue
                pieces.append(_e(original[pos:lo]))
                pieces.append(f'<span class="fine-review" title="문법·문체 정밀 검토 범위">{_e(original[lo:hi])}</span>')
                pos = hi
            return "".join(pieces)+_e(original[pos:y])
        pieces, pos = [], a
        for (s, e, cat, name) in marks[bisect.bisect_left(starts, a):bisect.bisect_right(starts, b)]:
            if e > b or s < pos:
                continue
            pieces.append(rt(pos,s))
            cls = "hm" if cat == "human" else "mk"
            pieces.append(f'<span class="{cls}" style="--c:{COLORS.get(cat, "#999")}" title="{_e(name)}">{rt(s,e)}</span>')
            pos = e
        pieces.append(rt(pos,b))
        badge = f'<span class="pb" style="background:{VERDICT_COLOR[u["verdict"]] if u else "#999"}">{str(round(prob * 100)) + "%" if u["verdict"] != "unknown" else "-"}</span>' if u and p["index"] == u["paragraphs"][0] else '<span class="pb ghost"></span>'
        sus = " sus" if hs or (u and u["verdict"] in ("ai", "mixed")) else ""
        bg = _bg(prob) if not res["summary"].get("score_model") or (u and u["verdict"] in ("ai","mixed")) else "transparent"
        out.append(f'<div class="para{sus}" id="p{p["index"]}">{badge}<div class="pt" style="background:{bg}">{"".join(pieces)}</div></div>')
    return "\n".join(out)


def _traces(res: dict) -> str:
    out = []
    for i, t in enumerate(res["traces"], 1):
        exs = "".join(
            f'<a class="ex" href="#p{ex["para"]}"><span class="pn">{ex["para"] + 1}문단</span> {_e(ex["text"])}</a>'
            for ex in t["examples"][:6])
        more = f'<div class="more">예시 {t["count"] - 6}개 더 있음</div>' if t["count"] > 6 else ""
        infl = ("번역 소설 설정으로 제외" if t.get("excluded") else
                "감점 요인" if t["category"] == "human" else f'영향 {round(t["influence"] * 100)}%')
        base = f' · 사람 소설 기준 {t["human_per_k"]:.2f}/1000자, 이 글 {t["per_k"]:.2f}/1000자' if t["severity"] != "S1" else ""
        dim = "opacity:.55;" if t.get("excluded") else ""
        out.append(f'''<div class="card" data-cat="{t["category"]}" style="{dim}--c:{COLORS.get(t["category"], "#999")}">
<div class="ch"><span class="no">{i}</span><b>{_e(t["name"])}</b><span class="tag">{_e(t["category_ko"])}</span><span class="sev">{t["severity"]}</span>
<span class="cnt">{t["count"]}회 · {infl}</span></div>
<div class="exp">{_e(t["explain"])}</div>
<div class="src">근거: {_e(t["source"] or "이 앱 패턴 사전")}{base}</div>{exs}{more}</div>''')
    return "\n".join(out) or "<p>찾은 흔적이 없습니다.</p>"


def _metrics(res: dict) -> str:
    rows = []
    labels = res["labels"]
    judged = [u for u in res["units"] if u["verdict"] != "unknown"]
    names = sorted({k for u in judged for k, v in u["features"].items() if v is not None and (k in u["contributions"] or labels.get(k, "").startswith("[참고]"))})
    for n in names:
        vals = [(u["features"].get(n), u["chars"]) for u in judged if u["features"].get(n) is not None]
        if not vals:
            continue
        tot = sum(c for _, c in vals) or 1
        v = sum(x * c for x, c in vals) / tot
        contrib = sum(u["contributions"].get(n, 0) * u["chars"] for u in judged) / (sum(u["chars"] for u in judged) or 1)
        w = min(100, abs(contrib) * 40)
        side = "참고(판정 미반영)" if labels.get(n, "").startswith("[참고]") else ("AI 쪽" if contrib > 0 else "사람 쪽")
        col = "#d63838" if contrib > 0 else "#1f9d55"
        rows.append(f'<tr><td>{_e(labels.get(n, n))}</td><td class="num">{v:.3f}</td>'
                    f'<td><div class="bar"><div style="width:{w}%;background:{col}"></div></div></td><td>{side} {contrib:+.2f}</td></tr>')
    return "<table class='mt'><tr><th>지표</th><th>값</th><th>기존 신호 기여</th><th></th></tr>" + "".join(rows) + "</table>"


def render(res: dict, original: str) -> str:
    s = res["summary"]
    v = s["verdict"]
    rate = s.get("ai_rate") if s.get("ai_rate") is not None else s["prob"]
    prob = rate or 0
    shown = "-" if rate is None else "0.1 미만" if 0 < rate < .0005 else "99.9 초과" if .9995 <= rate < 1 else f"{rate*100:.1f}".removesuffix(".0")
    col = VERDICT_COLOR[v]
    st = res["stats"]
    chips = [f"{st['chars']:,}자", f"회차 {st['chapters']}", f"문단 {st['paragraphs']}", f"문장 {st['sentences']}",
             f"의심 문장 {st['suspicious_sentences']}개", f"탐지 표현 {st['trace_hits']}건", f"사람 신호 {st['human_signals']}건"]
    if st.get("excluded_chars", 0):
        chips.append(f"번역기 소개·요약 제외 {st['excluded_chars']:,}자")
    chips.append(f"인코딩: {res.get('encoding', '-')}")
    if s.get("coverage") is not None:
        chips.append(f"판독 범위 {s['coverage'] * 100:.1f}% (분석 구간의 글자 기준)")
    if res["options"]["translation_mode"]:
        chips.insert(0, "번역 소설 설정 (원작의 작성 주체를 확인할 수 없음)")
    direct = f'<span class="chip red">챗봇 답변형 표현 {s["direct_evidence"]}건: 문맥 확인 필요</span>' if s["direct_evidence"] else ""
    cats = s["categories"]
    stack = "".join(f'<div style="width:{c["share"] * 100:.1f}%;background:{COLORS.get(k, "#999")}" title="{_e(c["name"])}"></div>' for k, c in cats.items())
    legend = "".join(f'<span><i style="background:{COLORS.get(k, "#999")}"></i>{_e(c["name"])} {c["count"]}건 · {round(c["share"] * 100)}%</span>' for k, c in cats.items())
    sig = "".join(
        f'<div class="sr"><span>{_e(res["labels"].get(k, k))}</span><div class="bar"><div style="width:{min(100, abs(x) * 40):.0f}%;background:{"#d63838" if x > 0 else "#1f9d55"}"></div></div><b>{x:+.2f}</b></div>'
        for k, x in sorted(s["signal_contributions"].items(), key=lambda kv: -abs(kv[1]))[:8])
    calib = "" if res["profile_calibrated"] else '<div class="warn">아직 데이터로 보정하지 않은 임시 기준값으로 계산했습니다. 수치는 방향을 보는 참고용입니다.</div>'
    if s.get("reason") == "no_body":
        calib = '<div class="note">작품 소개·간략 요약을 제외하면 판독할 소설 본문이 없습니다.</div>'
    if s.get("score_model"):
        th = s["score_thresholds"]
        calib = (f'<div class="warn">제한된 한국어 소설 자료에서 보정한 문체 지수입니다. '
                 f'낮음 {th["low"]*100:.1f}점 미만 · 높음 {th["high"]*100:.1f}점 이상 · 그 사이는 판단 유보. '
                 f'정밀 검토 범위 {len(res.get("review_ranges", []))}개, 의심 구간 비중 {(s.get("share_suspect") or 0)*100:.1f}%. '
                 '노란색 밑줄 배경은 부분 검토 범위이며 기존 흔적은 별도입니다.</div>')
        if s.get("evidence_override"):
            calib += '<div class="note">기존 독립 흔적 근거도 문서 판정에 고려했습니다.</div>'
    lmnote = f'측정 모델: {_e(res["lm"])}' if res["lm"] else "측정 모델: 로컬 문체·문법·패턴 신호(외부 LLM 없음)"
    cps = ", ".join(f"{c + 1}번째 단위" for c in s["change_points"]) or "없음"
    deg = prob * 360
    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>판독 보고서 - {_e(res['file'])}</title>
<style>
body{{font-family:'Malgun Gothic','Apple SD Gothic Neo',sans-serif;background:#eceff8;color:#1b2130;margin:0;padding:24px}}
.box{{background:#fff;border:1px solid #cbd2e0;border-radius:10px;padding:20px 24px;margin:0 auto 16px;max-width:1100px}}
.top{{display:flex;gap:28px;align-items:center}}
.gauge{{width:150px;height:150px;border-radius:50%;background:conic-gradient({col} {deg}deg,#e1e6f1 0);display:flex;align-items:center;justify-content:center;flex:none}}
.gauge div{{width:118px;height:118px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center}}
.gauge b{{font-size:34px}} .gauge small{{color:#777}}
h1{{font-size:22px;margin:0 0 8px;color:{col}}} h1 small{{color:#666;font-size:14px;font-weight:normal}}
.chip{{display:inline-block;border:1px solid #ddd;border-radius:14px;padding:3px 10px;margin:2px;font-size:13px;color:#555}}
.chip.red{{border-color:#d63838;color:#d63838}}
.sr{{display:grid;grid-template-columns:220px 1fr 50px;gap:10px;align-items:center;font-size:13px;margin:4px 0}}
.bar{{height:8px;background:#e1e6f1;border-radius:4px;overflow:hidden}} .bar div{{height:8px;border-radius:4px}}
.stack{{display:flex;height:14px;border-radius:7px;overflow:hidden;margin:10px 0}}
.legend span{{display:inline-block;margin:4px 14px 4px 0;font-size:13px}} .legend i{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}}
.warn{{background:#fff7e0;border:1px solid #f0d58a;border-radius:8px;padding:8px 12px;font-size:13px;margin-top:10px}}
.note{{font-size:12px;color:#777;margin-top:8px}}
.tabs input{{display:none}} .tabs label{{display:inline-block;padding:8px 16px;cursor:pointer;border-bottom:3px solid transparent;font-weight:bold;color:#777}}
#t1:checked~.l1,#t2:checked~.l2,#t3:checked~.l3{{border-color:#2e62c4;color:#222}}
.pane{{display:none;padding-top:12px}} #t1:checked~.p1,#t2:checked~.p2,#t3:checked~.p3{{display:block}}
.card{{border:1px solid #cbd2e0;border-left:4px solid var(--c);border-radius:10px;padding:12px 16px;margin:10px 0}}
.ch{{display:flex;gap:8px;align-items:center}} .ch .no{{color:#999}} .tag{{background:var(--c);color:#fff;border-radius:10px;padding:1px 8px;font-size:12px}}
.sev{{font-size:11px;color:#777;border:1px solid #ccc;border-radius:6px;padding:0 5px}} .cnt{{margin-left:auto;font-size:13px;color:#555}}
.exp{{margin:6px 0 2px}} .src{{font-size:12px;color:#888;margin-bottom:6px}}
.ex{{display:block;background:#f7f9fd;border-radius:6px;padding:5px 10px;margin:4px 0;color:#333;text-decoration:none;font-size:14px}}
.pn{{color:#999;font-size:12px;margin-right:6px}} .more{{font-size:12px;color:#2e62c4}}
.para{{display:flex;gap:10px;margin:6px 0}} .pb{{flex:none;width:44px;height:22px;border-radius:6px;color:#fff;font-size:12px;text-align:center;line-height:22px}}
.pb.ghost{{background:none}} .pt{{line-height:1.9;padding:2px 6px;border-radius:4px;white-space:pre-wrap}}
.fine-review{{background:#fff1c7;box-shadow:inset 0 -1px #dc9912}} .mk{{border-bottom:2px solid var(--c)}} .hm{{border-bottom:2px dotted var(--c)}}
#sonly:checked~.p2 .para:not(.sus){{display:none}}
.mt{{width:100%;border-collapse:collapse;font-size:14px}} .mt td,.mt th{{border-bottom:1px solid #eee;padding:6px;text-align:left}} .num{{text-align:right}}
.mt .bar{{width:180px}}
</style></head><body>
<div class="box"><div class="top"><div class="gauge"><div><b>{shown}</b><small>AI 문체 의심도</small></div></div>
<div><h1>{_e(s['verdict_ko'])} <small>{_e(res['file'])}</small></h1>
{direct}{''.join(f'<span class="chip">{_e(c)}</span>' for c in chips)}
<div style="margin-top:12px">{sig}</div>
<div class="note">{lmnote} · 보정 프로필 {_e(s.get("score_model",res["profile"]))} · 패턴 사전 {_e(res['patterns_version'])} · 민감도 {_e(res['options']['sensitivity'])} · 문체 급변 지점: {cps}</div>
{calib}<div class="note">의심도 및 의심 구간 비중은 판독된 구간을 기준으로 합니다. 원작의 작성 주체나 AI 사용 비율을 확정하지 않습니다.</div></div></div></div>
<div class="box"><b>흔적 범주별 비중</b><div class="stack">{stack}</div><div class="legend">{legend}</div></div>
<div class="box tabs">
<input type="radio" name="t" id="t1" checked><input type="radio" name="t" id="t2"><input type="radio" name="t" id="t3"><input type="checkbox" id="sonly">
<label for="t1" class="l1">흔적 목록 {sum(1 for t in res['traces'] if t['category'] != 'human')}</label><label for="t2" class="l2">문서 보기</label><label for="t3" class="l3">통계 지표</label>
<div class="pane p1">{_traces(res)}</div>
<div class="pane p2"><label for="sonly" style="font-weight:normal;font-size:13px;cursor:pointer">☐ 의심 문단만 보기(체크 전환)</label>{_doc_view(res, original)}</div>
<div class="pane p3">{_metrics(res)}</div>
</div>
<div class="box note">이 판정은 참고용이며 증거가 아닙니다. 사람이 쓴 글도 높게 나올 수 있으니 근거를 읽고 판단하십시오. 파일은 이 PC 안에서만 처리되었습니다.<br>글탐정 · 야문 AI 문장 판독기 {_e(res['app_version'])}</div>
</body></html>"""


def _round(o, nd=4):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    return o


def write_json(res: dict, path: str, detail: bool = False):
    """판독 결과 자료 파일. 기본은 문장별 점수(아주 큰 소설에서 수십 MB)를 빼고, 소수는 넷째 자리로 줄인다.
    임시 파일에 다 쓴 뒤 바꿔 넣어, 저장 중 꺼져도 반쯤 쓴 파일이 남지 않게 한다."""
    data = res if detail else {k: v for k, v in res.items() if k != "sentences"}
    rounded = _round(data)
    # Preserve the actual continuous document index and alt index, not a rounded endpoint.
    for k in ("prob", "ai_rate", "alt_rate"):
        if k in data["summary"]:
            rounded["summary"][k] = data["summary"][k]
    write_atomic(path, json.dumps(rounded, ensure_ascii=False, separators=(",", ":")))


def write_atomic(path: str, text: str):
    tmp = path + ".저장중"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)
