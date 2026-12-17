"""E 신호: 사람 소설로 만든 글자 3-gram 모델(Ghostbuster식 '약한 모델').

사람 글 말뭉치에서 글자 3-gram 빈도를 세어 두고, 검사할 글의 글자별 놀람(-log p)을 잰다.
- E_ngram_surprisal : 평균 놀람. 사람 소설 통계와 얼마나 닮았는지
- E_ngram_cv        : 문장별 놀람의 변동계수
- E_gap             : (n-gram 놀람) − (언어모델 놀람). 언어모델에게만 유난히 쉬운 글이면 커짐 → AI 쪽
모델 파일이 없으면 이 신호는 건너뛴다(판정은 나머지 신호로).
"""
from __future__ import annotations

import gzip
import math
import os
import pickle
import re
from collections import Counter, defaultdict

DISCOUNT = 0.75


class CharTrigramLM:
    def __init__(self):
        self.uni: Counter = Counter()
        self.bi: Counter = Counter()
        self.tri: Counter = Counter()
        self.bi_ctx: Counter = Counter()      # (a) 뒤에 나온 횟수
        self.tri_ctx: Counter = Counter()     # (a,b) 뒤에 나온 횟수
        self.bi_types: defaultdict = defaultdict(int)
        self.tri_types: defaultdict = defaultdict(int)
        self.total = 0
        self.vocab = 1

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"\s+", " ", text)

    def train(self, texts):
        for t in texts:
            s = "\x02\x02" + self._clean(t) + "\x03"
            for i in range(2, len(s)):
                a, b, c = s[i - 2], s[i - 1], s[i]
                self.uni[c] += 1
                self.bi[(b, c)] += 1
                self.tri[(a, b, c)] += 1
                self.bi_ctx[b] += 1
                self.tri_ctx[(a, b)] += 1
        for (b, _c) in self.bi:
            self.bi_types[b] += 1
        for (a, b, _c) in self.tri:
            self.tri_types[(a, b)] += 1
        self.total = sum(self.uni.values())
        self.vocab = max(1, len(self.uni))

    def prob(self, a: str, b: str, c: str) -> float:
        p_uni = (self.uni.get(c, 0) + 0.5) / (self.total + 0.5 * self.vocab)
        n_b = self.bi_ctx.get(b, 0)
        if n_b:
            lam = DISCOUNT * self.bi_types[b] / n_b
            p_bi = max(self.bi.get((b, c), 0) - DISCOUNT, 0) / n_b + lam * p_uni
        else:
            p_bi = p_uni
        n_ab = self.tri_ctx.get((a, b), 0)
        if n_ab:
            lam = DISCOUNT * self.tri_types[(a, b)] / n_ab
            return max(self.tri.get((a, b, c), 0) - DISCOUNT, 0) / n_ab + lam * p_bi
        return p_bi

    def surprisals(self, text: str) -> list[float]:
        s = "\x02\x02" + self._clean(text)
        return [-math.log(self.prob(s[i - 2], s[i - 1], s[i])) for i in range(2, len(s))]

    def save(self, path: str):
        with gzip.open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: str) -> "CharTrigramLM":
        m = cls()
        with gzip.open(path, "rb") as f:
            m.__dict__.update(pickle.load(f))
        return m


def compute_unit(model: CharTrigramLM | None, text: str, sentences: list[str]) -> dict:
    if model is None or not text.strip():
        return {}
    s = model.surprisals(text)
    if not s:
        return {}
    per_sent = []
    for st in sentences:
        ss = model.surprisals(st)
        if ss:
            per_sent.append(sum(ss) / len(ss))
    m = sum(s) / len(s)
    cv = 0.0
    if len(per_sent) >= 2:
        mm = sum(per_sent) / len(per_sent)
        sd = math.sqrt(sum((x - mm) ** 2 for x in per_sent) / (len(per_sent) - 1))
        cv = sd / mm if mm else 0.0
    return {"E_ngram_surprisal": m, "E_ngram_cv": cv}


def default_model_path(profile_dir: str) -> str:
    return os.path.join(profile_dir, "ngram_human.pkl.gz")
