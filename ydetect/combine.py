"""결합·보정·판정·이유.

신호 값 → (보정 프로필의 평균·표준편차로) 표준화 → 가중합(로지스틱) → AI 가능성.
없는 신호(예: GPU 모델 없이 실행)는 빼고 계산한다. 판정은 4단계:
  AI / 혼합 / 사람 / 판정 불가(최소 길이 미만)
직접 증거(챗봇 잔재)가 있으면 그 단위는 AI 쪽으로 확정하고 따로 표시한다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from .signals.stylometry import FEATURES as C_LABELS

LABELS = dict(C_LABELS)
LABELS.update({
    "F_chatbot": "챗봇 잔재", "F_novel_cliche": "소설 상투구", "F_translationese": "번역투",
    "F_ai_idiom": "AI 관용구", "F_connective": "기계적 접속사", "F_structure": "구조·대구",
    "F_format": "서식·기호", "F_hedge": "완곡·형식명사", "F_triad": "세 개 나열",
    "F_human": "사람 신호(구어·감탄·화자 개입)",
    "A_binoculars": "두 모델 비교(Binoculars)", "B_fastdetect": "확률 쏠림(Fast-DetectGPT)",
    "D_logrank": "평균 로그 순위", "D_entropy": "예측 엔트로피", "D_gltr_top10": "상위 10등 토큰 비율",
    "D_ppl_sent_cv": "문장별 예측도 변동(버스티니스)", "E_ngram_cv": "사람 소설 통계 대비 변동",
})
VERDICT_KO = {"uncertain": "판단 유보(문체 신호 경계)", "ai": "AI 작성 가능성 높음", "mixed": "혼합(일부 AI 가능성)",
              "human": "사람 작성 가능성 높음", "unknown": "판정 불가(글이 짧음)",
              "not_korean": "판정 불가(한국어 전용)"}


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


@dataclass
class Profile:
    data: dict

    @classmethod
    def load(cls, path: str) -> "Profile":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @property
    def pid(self) -> str:
        return self.data.get("profile_id", "?")

    def thresholds(self, sensitivity: str) -> dict:
        return self.data["thresholds"][sensitivity]


# 신호 묶음: 한 묶음이 혼자 판정을 좌우하지 못하게 묶음별 기여 상한을 둔다(오판 방지)
FAMILY_OF = {"C": "style", "F": "pattern", "A": "lm", "B": "lm", "D": "lm", "E": "ngram"}
DEFAULT_CAPS = {"style": [-1.5, 1.5], "pattern": [-2.0, 4.0], "lm": [-4.0, 4.0], "ngram": [-1.0, 1.0]}
# AI 쪽 판정에 필요한 '독립 증거' 묶음(문체 수치만으로는 AI로 판정하지 않는다)
EVIDENCE_FAMILIES = ("pattern", "lm")


def family(name: str) -> str:
    return FAMILY_OF.get(name[:1], "style")


@dataclass
class UnitScore:
    prob: float
    logit: float
    contributions: dict = field(default_factory=dict)   # 특징 → 기여(+는 AI 쪽)
    z: dict = field(default_factory=dict)
    direct: bool = False
    families: dict = field(default_factory=dict)        # 묶음 → 상한 적용 뒤 기여
    gated: bool = False                                 # 독립 증거가 없어 숫자를 낮췄는지


def score_unit(features: dict, profile: Profile, neutral: tuple = ()) -> UnitScore:
    """neutral: 계산에서 뺄 특징(번역 소설 설정 등)."""
    logit = float(profile.data.get("intercept", 0.0))
    caps = profile.data.get("family_caps", DEFAULT_CAPS)
    contrib, zs, fam_sum = {}, {}, {}
    for name, spec in profile.data["features"].items():
        if name not in features or features[name] is None or name in neutral:
            continue
        sd = spec.get("sd", 1.0) or 1.0
        z = max(-3.0, min(3.0, (features[name] - spec.get("mu", 0.0)) / sd))
        c = spec["w"] * z
        if "cap" in spec:                      # 검증 전 특징은 한 특징이 움직일 수 있는 폭을 제한
            c = max(-spec["cap"], min(spec["cap"], c))
        zs[name] = z
        contrib[name] = c
        f = family(name)
        fam_sum[f] = fam_sum.get(f, 0.0) + c
    fams = {}
    for f, v in fam_sum.items():
        lo, hi = caps.get(f, [-99, 99])
        fams[f] = max(lo, min(hi, v))
        logit += fams[f]
    p = sigmoid(logit)
    direct = bool(features.get("F_direct"))
    if direct:
        p = max(p, 0.97)
    return UnitScore(p, logit, contrib, zs, direct, fams)


def has_evidence(us: UnitScore, need: float = 0.8) -> bool:
    """문체 외의 독립 증거(흔적 패턴 또는 언어모델)가 AI 쪽으로 충분한가."""
    return us.direct or any(us.families.get(f, 0.0) >= need for f in EVIDENCE_FAMILIES)


def verdict(prob: float, chars: int, profile: Profile, sensitivity: str, us: UnitScore | None = None) -> str:
    if chars < profile.data.get("min_unit_chars", 300):
        return "unknown"
    th = profile.thresholds(sensitivity)
    if us is not None and not us.direct:
        # 오판 방지: AI는 독립 증거가 뚜렷할 때만, 혼합도 약한 증거라도 있을 때만
        if prob >= th["ai"] and has_evidence(us, 0.8):
            return "ai"
        if prob >= th["mixed"] and has_evidence(us, 0.4):
            return "mixed"
        return "human"
    if prob >= th["ai"]:
        return "ai"
    if prob >= th["mixed"]:
        return "mixed"
    return "human"


def _longest_run(flags: list[bool]) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def unit_ai_share(u: dict, th: dict) -> float:
    """구간 하나가 'AI로 보이는 글'에 얼마만큼 들어가는지(0~1).
    판정(AI/혼합/사람)은 독립 증거를 요구해 보수적으로 내리지만, 작성률은 구간의 본래 점수(raw_prob)로
    '애매 기준 - 0.10'에서 0, 'AI 기준 - 0.05'에서 1이 되도록 고르게 센다.
    → AI 번역·AI 교정처럼 흔적 표현은 적고 문체 전체가 AI 쪽인 글도 숫자에 드러나고,
      사람 소설은 대부분 구간이 기준 아래라 낮게 나온다."""
    if u["verdict"] == "ai":
        return 1.0
    p = u.get("raw_prob", u["prob"])
    lo, hi = th["mixed"] - 0.10, th["ai"] - 0.05
    return max(0.0, min(1.0, (p - lo) / max(1e-6, hi - lo)))


def aggregate(units: list[dict], profile: Profile, sensitivity: str, has_direct: bool) -> dict:
    judged = [u for u in units if u["verdict"] != "unknown"]
    if not judged:
        # 짧은 글이라도 챗봇 잔재(직접 증거)는 길이와 상관없이 판정한다
        if has_direct and units:
            return {"prob": max(u["prob"] for u in units), "verdict": "ai", "share_ai": 1.0, "share_mixed": 0.0,
                    "ai_rate": 1.0, "rate_evidence": 1.0, "rate_style": 0.0, "share_suspect": None,
                    "coverage": 0.0, "share_unknown": 1.0, "direct_only": True}
        return {"prob": None, "verdict": "unknown", "share_ai": 0.0, "share_mixed": 0.0, "ai_rate": None, "coverage": 0.0, "share_unknown": 1.0}
    tot = sum(u["chars"] for u in judged)
    tot_all = sum(u["chars"] for u in units) or 1
    share_unknown = 1 - tot / tot_all         # 판정 불가(짧은 회차 등) 구간의 글자 비중
    prob = sum(u["prob"] * u["chars"] for u in judged) / tot
    share_ai = sum(u["chars"] for u in judged if u["verdict"] == "ai") / tot
    share_mixed = sum(u["chars"] for u in judged if u["verdict"] == "mixed") / tot
    th = profile.thresholds(sensitivity)
    shares = [(unit_ai_share(u, th), u) for u in judged]
    ai_rate = sum(x * u["chars"] for x, u in shares) / tot
    # 내역: 판정도 AI·혼합인 구간(근거 뚜렷) / 판정은 사람이지만 문체가 AI 쪽인 구간(문체만)
    rate_evidence = sum(x * u["chars"] for x, u in shares if u["verdict"] in ("ai", "mixed")) / tot
    rate_style = ai_rate - rate_evidence
    # 판정 규칙(1.0.3): 글자 수 기준 비중으로 판정한다.
    # 연속 구간은 장편일수록 우연히 생기기 쉬우므로, 필요한 연속 길이를 구간 수에 비례해 늘린다.
    flags = [u["verdict"] in ("ai", "mixed") for u in units]
    run = _longest_run(flags)
    n = len(judged)
    share_sus = share_ai + share_mixed
    need_run = max(3, math.ceil(0.005 * n))
    style_wide = False
    if share_ai >= 0.5 and prob >= th["ai"]:
        v = "ai"
    elif has_direct and share_sus >= 0.5:
        v = "ai"
    elif share_sus >= 0.10 or (run >= need_run and share_sus >= 0.02):
        v = "mixed"
    elif has_direct:
        v = "mixed"            # 챗봇 잔재는 AI 손을 거친 흔적이지만, 한 줄로 글 전체를 AI로 보지는 않는다
    elif n <= 2 and share_ai >= 0.5:
        v = "mixed"            # 아주 짧은 글: 혼합까지만
    elif ai_rate >= 0.30:
        # 흔적 표현은 적어도 글 전체 문체가 AI 쪽(AI 번역·AI 교정에서 흔함) → 숫자와 판정이 어긋나지 않게 혼합
        v, style_wide = "mixed", True
    else:
        v = "human"
    return {"prob": prob, "verdict": v, "share_ai": share_ai, "share_mixed": share_mixed,
            "longest_run": run, "ai_rate": ai_rate, "rate_evidence": rate_evidence,
            "rate_style": max(0.0, rate_style), "style_wide": style_wide,
            "share_suspect": share_sus, "need_run": need_run, "share_unknown": share_unknown, "coverage": 1 - share_unknown}


def _fmt(v: float) -> str:
    return f"{v:.2f}" if abs(v) < 100 else f"{v:.0f}"


def reasons(us: UnitScore, features: dict, profile: Profile, hit_names: list[str],
            neighbor_delta: float | None) -> list[str]:
    """③ 이유: 근거 수치로 만든 정해진 문장. LLM을 쓰지 않는다."""
    out: list[str] = []
    if us.direct:
        out.append("챗봇 답변형 표현이 본문에 있음(문맥 확인 필요)")
    if hit_names:
        uniq = list(dict.fromkeys(hit_names))
        out.append("흔적 표현: " + ", ".join(uniq[:4]) + (f" 외 {len(uniq) - 4}개" if len(uniq) > 4 else ""))
    def line(n: str, prefix: str) -> str:
        spec = profile.data["features"][n]
        side = "높음" if (features[n] - spec["mu"]) > 0 else "낮음"
        return f"{prefix}{LABELS.get(n, n)} {side} ({_fmt(features[n])}, 사람 소설 기준 {_fmt(spec['mu'])})"

    pos = sorted(((c, n) for n, c in us.contributions.items() if c > 0.25 and not n.startswith("F_")), reverse=True)
    neg = sorted(((c, n) for n, c in us.contributions.items() if c < -0.25), key=lambda x: x[0])
    ai_side = [line(n, "AI 쪽: ") for _, n in pos[:3]]
    human_side = [line(n, "사람 쪽: ") if not n.startswith("F_") else f"사람 쪽: {LABELS.get(n, n)}"
                  for _, n in neg[:3]]
    if neighbor_delta is not None and neighbor_delta > 0.3:
        ai_side.insert(0, f"AI 쪽: 앞뒤 문단보다 AI 가능성이 {round(neighbor_delta * 100)}%p 높게 튐")
    if us.gated:
        out.insert(0, "문체 수치만 AI 쪽이고 흔적·언어모델 같은 독립 증거가 약해 AI로 보지 않음(오판 방지)")
    # 판정 방향의 근거를 먼저, 반대 방향은 하나만
    if us.prob >= 0.5:
        out += ai_side + human_side[:1]
    else:
        out += human_side + ai_side[:1]
    return out


def change_points(probs: list[float]) -> list[int]:
    """문단 점수 흐름에서 급변 지점(단위 번호) 찾기. 단위가 8개 미만이면 생략."""
    """이진 분할(binary segmentation): 구간을 둘로 나눴을 때 제곱오차가 가장 줄어드는
    지점을 찾고, 줄어든 양이 벌점보다 크면 나눠서 양쪽을 다시 살핀다(외부 라이브러리 없음)."""
    if len(probs) < 8:
        return []
    min_size, pen = 3, 0.5
    xs = list(probs)
    # 누적합으로 구간 제곱오차를 바로 계산(긴 소설에서도 빠르게)
    c1, c2 = [0.0], [0.0]
    for v in xs:
        c1.append(c1[-1] + v)
        c2.append(c2[-1] + v * v)

    def cost(a, b):
        n = b - a
        s1 = c1[b] - c1[a]
        return max(0.0, (c2[b] - c2[a]) - s1 * s1 / n)

    found: list[int] = []

    def split(a, b):
        if b - a < 2 * min_size:
            return
        base = cost(a, b)
        best, at = 0.0, None
        for k in range(a + min_size, b - min_size + 1):
            gain = base - cost(a, k) - cost(k, b)
            if gain > best:
                best, at = gain, k
        if at is not None and best > pen * 0.1:
            left = sum(xs[max(a, at - 3):at]) / min(3, at - a)
            right = sum(xs[at:min(b, at + 3)]) / min(3, b - at)
            if abs(left - right) >= 0.25:
                found.append(at)
            split(a, at)
            split(at, b)

    split(0, len(xs))
    return sorted(set(found))
