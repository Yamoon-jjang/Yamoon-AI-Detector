"""A·B·D 신호: 언어모델 확률로 재는 무학습 검출 지표.

언어모델에게 '이 글이 AI냐'고 묻지 않는다. 다음 토큰 확률(logits)만 읽어
아래 수치를 계산한다. 모델 실행은 LogitsProvider가 맡고, 수식은 numpy로만 계산한다.
그래서 PC(GPU, transformers)와 시험(가짜 확률)에서 같은 수식을 쓴다.

  A  binoculars      : log-PPL(performer) / cross-PPL(observer→performer). 낮을수록 AI
                       (Hans et al. 2024, github.com/ahans30/Binoculars)
  B  fastdetect      : 조건부 확률 곡률(분석식). 높을수록 AI
                       (Bao et al. 2024, github.com/baoguangsheng/fast-detect-gpt)
  D  loglik          : 평균 로그우도. 높을수록 AI (Solaiman 2019)
     logrank         : 평균 로그 순위. 낮을수록 AI (Mitchell 2023)
     entropy         : 평균 예측 엔트로피. 낮을수록 AI (Gehrmann 2019)
     lrr             : 로그우도/로그순위 비율 (Su et al. 2023, DetectLLM)
     gltr_top10 등   : 상위 10·100·1000등 안에 든 토큰 비율 (GLTR)
     ppl_sent_cv     : 문장별 퍼플렉서티 변동계수(버스티니스)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class LogitsProvider(Protocol):
    name: str

    def logits(self, text: str) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        """반환: (observer_logits[T,V], performer_logits[T,V], token_char_spans[T])
        logits[t]는 토큰 t를 예측하는 분포(즉 t-1까지 본 뒤)."""
        ...


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


@dataclass
class TokenStats:
    logp: np.ndarray        # 실제 토큰 로그확률 (performer 기준)
    rank: np.ndarray        # 1부터
    entropy: np.ndarray
    xent: np.ndarray        # observer 분포와 performer 로그확률의 교차 엔트로피
    fd_mean: np.ndarray     # Fast-DetectGPT 기대값
    fd_var: np.ndarray      # Fast-DetectGPT 분산


def token_stats(obs_logits: np.ndarray, perf_logits: np.ndarray, ids: np.ndarray) -> TokenStats:
    lp_perf = _log_softmax(perf_logits.astype(np.float64))
    lp_obs = _log_softmax(obs_logits.astype(np.float64))
    p_obs = np.exp(lp_obs)
    p_perf = np.exp(lp_perf)
    T = ids.shape[0]
    idx = np.arange(T)
    logp = lp_perf[idx, ids]
    rank = (lp_perf > logp[:, None]).sum(axis=1) + 1
    entropy = -(p_perf * lp_perf).sum(axis=1)
    xent = -(p_obs * lp_perf).sum(axis=1)
    # Fast-DetectGPT 분석식: 표본 분포(observer)로 본 점수 모델(performer) 로그확률의 평균·분산
    fd_mean = (p_obs * lp_perf).sum(axis=1)
    fd_var = (p_obs * lp_perf ** 2).sum(axis=1) - fd_mean ** 2
    return TokenStats(logp, rank, entropy, xent, fd_mean, fd_var)


def scores_from_stats(st: TokenStats, sent_bounds: list[tuple[int, int]] | None = None) -> dict:
    n = max(1, st.logp.shape[0])
    ll = float(st.logp.mean())
    logrank = float(np.log(st.rank).mean())
    ppl_log = -ll                                   # log-PPL
    x_ppl = float(st.xent.mean())
    out = {
        "D_loglik": ll,
        "D_logrank": logrank,
        "D_entropy": float(st.entropy.mean()),
        "D_lrr": float(min(50.0, -ll / max(0.05, logrank))),
        "D_gltr_top10": float((st.rank <= 10).mean()),
        "D_gltr_top100": float((st.rank <= 100).mean()),
        "D_gltr_top1000": float((st.rank <= 1000).mean()),
        "A_binoculars": float(ppl_log / max(1e-6, x_ppl)),
        "B_fastdetect": float((st.logp.sum() - st.fd_mean.sum()) / math.sqrt(max(1e-9, st.fd_var.sum()))),
        "lm_tokens": n,
    }
    if sent_bounds:
        ppls = [float(-st.logp[a:b].mean()) for a, b in sent_bounds if b > a]
        if len(ppls) >= 2:
            m = sum(ppls) / len(ppls)
            sd = math.sqrt(sum((p - m) ** 2 for p in ppls) / (len(ppls) - 1))
            out["D_ppl_sent_cv"] = sd / m if m else 0.0
    return out


def token_surprisal_per_char(st: TokenStats, spans: list[tuple[int, int]], length: int) -> np.ndarray:
    """문장 색칠용: 글자마다 그 글자를 덮는 토큰의 놀람(−log p)."""
    out = np.zeros(length)
    for (a, b), lp in zip(spans, st.logp):
        out[a:b] = -lp
    return out


class TransformersProvider:
    """PC용: 같은 계열 기본형(observer)·대화형(performer) 모델 한 쌍.
    torch·transformers가 있는 환경에서만 불러온다."""

    def __init__(self, observer: str, performer: str, device: str = "auto", max_tokens: int = 512,
                 dtype: str = "auto"):
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = f"{observer} | {performer}"
        self.tok = AutoTokenizer.from_pretrained(observer)
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        td = {"auto": (torch.bfloat16 if dev == "cuda" else torch.float32),
              "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self.obs = AutoModelForCausalLM.from_pretrained(observer, torch_dtype=td).to(dev).eval()
        self.perf = AutoModelForCausalLM.from_pretrained(performer, torch_dtype=td).to(dev).eval()
        self.dev = dev
        self.max_tokens = max_tokens

    def logits(self, text: str):
        torch = self.torch
        enc = self.tok(text, return_tensors="pt", return_offsets_mapping=True,
                       truncation=True, max_length=self.max_tokens)
        ids = enc["input_ids"].to(self.dev)
        with torch.no_grad():
            lo = self.obs(ids).logits[0, :-1].float().cpu().numpy()
            lp = self.perf(ids).logits[0, :-1].float().cpu().numpy()
        target = enc["input_ids"][0, 1:].numpy()
        spans = [tuple(x) for x in enc["offset_mapping"][0, 1:].tolist()]
        return lo, lp, spans, target


class FakeProvider:
    """시험용: 글자 단위 '토큰'과 단순 확률표로 계산 경로를 검증한다.
    peaked=True면 모델이 실제 글자를 잘 맞히는 상황(AI 글 흉내)을 만든다."""

    def __init__(self, vocab: str, peaked: bool, seed: int = 0):
        self.name = "fake"
        self.vocab = {ch: i for i, ch in enumerate(vocab)}
        self.V = len(vocab)
        self.peaked = peaked
        self.rng = np.random.default_rng(seed)

    def logits(self, text: str):
        ids = np.array([self.vocab.get(c, 0) for c in text])
        T = len(ids) - 1
        base = self.rng.normal(0, 1, size=(T, self.V))
        lo = base.copy()
        lp = base + self.rng.normal(0, 0.3, size=(T, self.V))
        boost = 6.0 if self.peaked else 0.5
        lo[np.arange(T), ids[1:]] += boost
        lp[np.arange(T), ids[1:]] += boost
        spans = [(i + 1, i + 2) for i in range(T)]
        return lo, lp, spans, ids[1:]


def compute_unit(provider, text: str, sentence_char_bounds: list[tuple[int, int]] | None = None) -> dict:
    lo, lp, spans, target = provider.logits(text)
    if len(target) < 8:
        return {}
    st = token_stats(lo, lp, np.asarray(target))
    sb = None
    if sentence_char_bounds:
        sb = []
        for a, b in sentence_char_bounds:
            ti = [k for k, (x, y) in enumerate(spans) if x >= a and y <= b]
            if ti:
                sb.append((ti[0], ti[-1] + 1))
    return scores_from_stats(st, sb)
