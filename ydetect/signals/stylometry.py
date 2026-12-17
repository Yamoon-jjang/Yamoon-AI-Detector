"""C 신호: 한국어 문체 수치 14개 (Kiwi 형태소 분석).

판정 단위(문단 묶음)마다 계산한다. 값의 방향(AI 쪽이 높은지 낮은지)은
보정 프로필의 가중치 부호가 정한다. 여기서는 측정만 한다.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from ..segment import compact_tokens, Segmented, Unit

FEATURES = {
    "C01_sent_len_cv": "문장 길이 변동계수(들쭉날쭉함)",
    "C02_ending_entropy": "종결어미 다양성(엔트로피)",
    "K01_nnb_spacing": "[참고] 의존명사 앞 띄어쓰기 비율",
    "K02_vx_spacing": "[참고] 보조용언 앞 띄어쓰기 비율",
    "K03_comma_per_sent": "[참고] 서술문 문장당 쉼표 수",
    "K04_comma_ctx_div": "[참고] 쉼표 앞 품사 다양성",
    "K05_pos_trigram_div": "[참고] 품사 3연속 다양성",
    "C03_start_repeat": "문장 첫머리 반복 비율",
    "C04_mid_len_ratio": "평균±20% 길이 문장 비율(고른 길이)",
    "C05_short_ratio": "짧은 문장(12자 이하) 비율",
    "C06_pronoun_rate": "그/그녀 대명사 밀도(문장당)",
    "C07_comma_rate": "쉼표 포함 문장 비율",
    "C08_dialogue_ratio": "대사 문장 비율",
    "C09_trigram_repeat": "3어절 묶음 반복 비율",
    "C10_para_len_cv": "문단 길이 변동계수",
    "C11_adj_adv_rate": "형용사·부사 비중",
    "C12_long_ratio": "긴 문장(60자 이상) 비율",
    "C13_spacing_dev": "띄어쓰기 개수 차이(기존 점수)",
    "K06_spacing_positions": "[참고] 띄어쓰기 위치 차이",
    "C14_pos_bigram_div": "품사 두 개 조합 다양성",
}


def _kiwi():
    from ..nlp import get_kiwi
    return get_kiwi()


def _cv(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    if m == 0:
        return 0.0
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(v) / m


def _entropy(counter: Counter) -> float:
    n = sum(counter.values())
    if n == 0:
        return 0.0
    return -sum(c / n * math.log2(c / n) for c in counter.values())


def _nospace_len(s: str) -> int:
    return len(re.sub(r"\s", "", s))


MIN_ENDINGS = 8     # 임시값: 종결어미 다양성을 잴 최소 유효 표본 수


def unit_features(u: Unit, para_lens: list[int], spaced: str | None = None) -> dict:
    kiwi = _kiwi()
    sents = [s for s in u.sentences if s.text.strip()]
    lens = [_nospace_len(s.text) for s in sents]
    narr = [s for s in sents if not s.dialogue]
    f: dict[str, float | None] = {}

    f["C01_sent_len_cv"] = _cv(lens) if len(lens) >= 2 else None
    mean = sum(lens) / len(lens) if lens else 0.0
    f["C04_mid_len_ratio"] = (sum(1 for x in lens if mean and abs(x - mean) <= 0.2 * mean) / len(lens)) if len(lens) >= 2 else None
    f["C05_short_ratio"] = (sum(1 for x in lens if x <= 12) / len(lens)) if lens else None
    f["C12_long_ratio"] = (sum(1 for x in lens if x >= 60) / len(lens)) if lens else None
    f["C07_comma_rate"] = (sum(1 for s in sents if "," in s.text) / len(sents)) if sents else None
    f["C08_dialogue_ratio"] = (sum(1 for s in sents if s.dialogue) / len(sents)) if sents else None
    f["C10_para_len_cv"] = _cv([float(x) for x in para_lens]) if len(para_lens) >= 2 else None

    endings: Counter = Counter()
    starts: list[str] = []
    pos_seq_all: list[str] = []
    adj_adv = 0
    morphs = 0
    pron = 0
    k_nnb = k_nnb_sp = k_vx = k_vx_sp = k_comma = 0
    k_comma_ctx: list[str] = []
    for s in narr:
        rec = s.toks if s.toks is not None else compact_tokens(
            [(t.form, t.tag, t.start) for t in kiwi.tokenize(s.text)], s.text)
        all_tags, key, pr = rec[0], rec[1], rec[2]
        k_nnb += rec[3]; k_nnb_sp += rec[4]; k_vx += rec[5]; k_vx_sp += rec[6]
        k_comma += rec[7]; k_comma_ctx.extend(rec[8])
        if not all_tags:
            continue
        if key:
            endings[key] += 1
        first = s.text.strip().split(" ")[0]
        starts.append(first)
        tags = [tg for tg in all_tags if not tg.startswith("S")]
        pos_seq_all.extend(tags + ["|"])
        adj_adv += sum(1 for t in tags if t in ("VA", "MAG"))
        morphs += len(tags)
        pron += pr
    # 서술문 종결 형태(선어말어미+종결어미, 예: 었+다 / ㄴ다 / 네)의 다양성.
    # 유효한 종결 표본이 적으면 측정하지 않는다(None → 판정에서 중립).
    n_end = sum(endings.values())
    f["C02_ending_entropy"] = _entropy(endings) if n_end >= MIN_ENDINGS else None
    rep = sum(1 for a, b in zip(starts, starts[1:]) if a == b)
    f["C03_start_repeat"] = rep / (len(starts) - 1) if len(starts) >= 2 else None
    f["C06_pronoun_rate"] = pron / len(narr) if narr else None
    f["C11_adj_adv_rate"] = adj_adv / morphs if morphs else None
    bigrams = [(a, b) for a, b in zip(pos_seq_all, pos_seq_all[1:]) if a != "|" and b != "|"]
    f["C14_pos_bigram_div"] = len(set(bigrams)) / len(bigrams) if bigrams else None
    # ── 참고 지표(1.0.4, KatFishNet 연구 참고): 측정·표시만 하고 판정에는 아직 쓰지 않는다 ──
    f["K01_nnb_spacing"] = k_nnb_sp / k_nnb if k_nnb >= 3 else None          # 의존명사(것·수·때…) 앞 띄어쓰기
    f["K02_vx_spacing"] = k_vx_sp / k_vx if k_vx >= 3 else None              # 보조용언(보다·버리다…) 앞 띄어쓰기
    f["K03_comma_per_sent"] = k_comma / max(1, len(narr)) if narr else None  # 서술문 한 문장당 쉼표 수
    f["K04_comma_ctx_div"] = len(set(k_comma_ctx)) / len(k_comma_ctx) if len(k_comma_ctx) >= 3 else None
    tris = [t for t in zip(pos_seq_all, pos_seq_all[1:], pos_seq_all[2:]) if "|" not in t]
    f["K05_pos_trigram_div"] = len(set(tris)) / len(tris) if len(tris) >= 20 else None

    words = re.findall(r"\S+", " ".join(s.text for s in narr))
    tri = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    c = Counter(tri)
    f["C09_trigram_repeat"] = sum(v for v in c.values() if v > 1) / len(tri) if tri else None

    # 띄어쓰기 흔들림: Kiwi 표준 띄어쓰기로 바꾼 결과와 공백 위치가 다른 비율
    f["K06_spacing_positions"] = None
    sample = _space_sample(u)
    if sample.strip():
        try:
            fixed = spaced if spaced is not None else kiwi.space(sample, reset_whitespace=False)
            f["K06_spacing_positions"] = spacing_deviation(sample, fixed)
            # 기존 점수는 공백 개수 차이만 사용. 위치 차이는 보정 전 참고 지표.
            a = len(sample.split()) - 1
            b = len(fixed.split()) - 1
            f["C13_spacing_dev"] = abs(a - b) / max(1, a) if f["K06_spacing_positions"] is not None else None
        except Exception:
            f["C13_spacing_dev"] = None
    else:
        f["C13_spacing_dev"] = None
    return f


def spacing_deviation(sample: str, fixed: str) -> float | None:
    # 같은 비공백 문자열의 글자 경계에서 비교한다. 이동한 공백은 개수가 같아도 다르다.
    def positions(s):
        words = s.split()
        n = 0
        boundaries = set()
        for w in words[:-1]:
            n += len(w)
            boundaries.add(n)
        return "".join(words), boundaries
    a, x = positions(sample)
    b, y = positions(fixed)
    if a != b or not a:
        return None
    return len(x ^ y) / max(1, len(x | y))


def _space_sample(u: Unit) -> str:
    return " ".join(s.text for s in u.sentences if s.text.strip() and not s.dialogue)[:1500]


SPACE_BATCH = 200


def compute(seg: Segmented, progress=None) -> list[dict]:
    """구간마다 문체 수치를 잰다. 띄어쓰기 검사는 구간 묶음을 한꺼번에 넘겨 여러 코어로 처리한다."""
    out = []
    n = max(1, len(seg.units))
    kiwi = _kiwi()
    for c in range(0, len(seg.units), SPACE_BATCH):
        chunk = seg.units[c:c + SPACE_BATCH]
        samples = [_space_sample(u) for u in chunk]
        try:
            spaced = list(kiwi.space([x if x.strip() else " " for x in samples], reset_whitespace=False))
        except Exception:
            spaced = [None] * len(chunk)
        for j, u in enumerate(chunk):
            k = c + j + 1
            plens = [_nospace_len(seg.paragraphs[i].text) for i in u.paragraphs]
            out.append(unit_features(u, plens, spaced[j]))
            if progress:
                progress(k / n, k, n)
    return out
