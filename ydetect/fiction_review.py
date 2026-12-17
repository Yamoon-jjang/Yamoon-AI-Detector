"""Frozen v1.0.8 Korean-fiction review model. No source texts or author IDs.
Document index and fine review are separate measurements, not authorship proof.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import gzip
import json
import math
import os
import re
import statistics

from .combine import sigmoid
from .nlp import get_kiwi

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "profiles", "fiction_review_v108.json.gz")
MODEL_ID = "fiction-review-1.0.8"


@lru_cache(maxsize=1)
def load_model():
    with gzip.open(MODEL_PATH, "rt", encoding="utf-8") as f:
        m = json.load(f)
    if m["schema"] != 1 or m["kiwi"] != "0.26.0":
        raise ValueError("Unsupported fiction review model")
    for k in ("syntax", "fine"):
        s = m[k]
        if len(s["coef"]) != len(s["idf"]) or len(s["idf"]) != len(s["vocabulary"]):
            raise ValueError("Invalid fiction review vocabulary")
    return m


def grammar(tokens):
    return [(tag + (":" + t.form if tag.startswith(("E", "J", "X")) else "")).replace(" ", "_")
            for t in tokens for tag in [t.tag.split("-")[0]]]


def syntax(m, tokens):
    counts = Counter()
    v = m["vocabulary"]
    for n in range(m["ngram_range"][0], m["ngram_range"][1] + 1):
        for j in range(len(tokens) - n + 1):
            k = v.get(" ".join(tokens[j:j+n]))
            if k is not None:
                counts[k] += 1
    w = {j: (1 + math.log(c)) * m["idf"][j] for j, c in counts.items()}
    norm = math.sqrt(sum(a*a for a in w.values()))
    return sigmoid(m["intercept"] + (sum(m["coef"][j]*a for j, a in w.items())/norm if norm else 0))


def style(m, features):
    x = []
    for i, k in enumerate(m["keys"]):
        y = features.get(k)
        y = m["median"][i] if y is None else y
        x.append(max(-4, min(4, (y-m["mean"][i])/m["scale"][i])))
    return sigmoid(m["intercept"] + sum(a*b for a, b in zip(m["coef"], x)))


def thresholds(m, profile, sens):
    c = m["calibration"]
    th, normal = profile.thresholds(sens), profile.thresholds("normal")
    return {"low": c["lo"]/100 + th["mixed"] - normal["mixed"],
            "high": c["hi"]/100 + th["ai"] - normal["ai"]}


def ns(text):
    return len(re.sub(r"\s", "", text))


def windows(doc, u, paragraphs):
    # Metadata between body paragraphs must not affect segmentation, grammar,
    # length, or score. For ordinary text retain exact original context.
    gaps = [(paragraphs[a].end, paragraphs[b].start) for a,b in zip(u.paragraphs,u.paragraphs[1:]) if b>a+1]
    def body_slice(a,b):
        if not gaps:
            return doc.text[a:b]
        pos=a; chunks=[]
        for x,y in gaps:
            if y<=a or x>=b:
                continue
            if x>pos:
                chunks.append(doc.text[pos:x])
            chunks.append("\n")
            pos=max(pos,y)
        chunks.append(doc.text[pos:b])
        return "".join(chunks)
    spans=[]
    a=b=None
    for sent in u.sentences:
        if a is None:
            a=sent.start
        b=sent.end
        if ns(body_slice(a,b))>=150:
            spans.append([a,b])
            a=b=None
    if a is not None:
        if spans and ns(body_slice(a,b))<120:
            spans[-1][1]=b
        else:
            spans.append([a,b])
    for a,b in spans:
        t=body_slice(a,b)
        if ns(t)>=120:
            yield a,b,t


def review(doc, seg, units, summary, profile, sens, progress, legacy_units=None, local=True):
    """Mutates summary and (ordinary mode only) unit annotations. Returns exact review ranges."""
    target = units if legacy_units is None else legacy_units
    eligible = [i for i,u in enumerate(target) if u["verdict"] != "unknown"]
    if not eligible:
        return []
    model = load_model()
    k = get_kiwi()
    coarse = {}
    count = len(eligible)
    # Use the same tokenization as the frozen validation; batches bound memory and allow stop.
    for z in range(0,count,64):
        batch = eligible[z:z+64]
        for i,toks in zip(batch,k.tokenize([seg.units[i].text for i in batch])):
            a = style(model["style"], units[i]["features"])
            b = syntax(model["syntax"], grammar(toks))
            coarse[i] = (a,b)
            if local:
                units[i]["review_score"] = .25*a+.75*b
                units[i]["review_style"] = a
                units[i]["review_syntax"] = b
        progress(.89+.045*min(count,z+len(batch))/count,"review",min(count,z+len(batch)),count)
    c = model["calibration"]
    total = sum(target[i]["chars"] for i in eligible)
    p = sum((c["style_weight"]*a+(1-c["style_weight"])*b)*target[i]["chars"]
            for i,(a,b) in coarse.items())/total
    index = sigmoid(c["coef"]*math.log(p/(1-p))+c["intercept"])
    th = thresholds(model,profile,sens)
    side = "human" if index < th["low"] else "ai" if index >= th["high"] else "uncertain"
    # Preserve independent legacy evidence; do not pretend the index is an authorship percentage.
    evidence = summary["verdict"] in ("ai","mixed") and not summary.get("style_wide")
    if evidence:
        side = summary["verdict"] if side != "ai" else side
    summary.update(prob=index, ai_rate=index, verdict=side, score_model=MODEL_ID,
                   score_thresholds=th, evidence_override=evidence,
                   rate_evidence=None, rate_style=None, style_wide=False)
    if not local:
        return []
    pco = {i:(a+b)/2 for i,(a,b) in coarse.items()}
    med = statistics.median(pco.values())
    mean = sum(pco[i]*target[i]["chars"] for i in eligible)/total
    hits = []
    # Frozen fine rule is fixed for all sensitivities; sensitivity still moves
    # legacy evidence and document thresholds. Do not inflate to whole parents.
    for n,i in enumerate(eligible):
        a,b = coarse[i]
        if target[i]["verdict"] not in ("ai","mixed") and a >= .50 and b >= .60:
            nb = max((pco[j] for j in (i-1,i+1) if j in pco),default=0)
            if pco[i]-med >= .10 or nb >= .65 or mean >= .65:
                u = seg.units[i]
                for x,y,window_text in windows(doc,u,seg.paragraphs):
                    fine = syntax(model["fine"],grammar(k.tokenize(window_text)))
                    if fine >= .50:
                        # Only body paragraph intersections count and display.
                        chars = sum(ns(doc.text[max(x,seg.paragraphs[j].start):min(y,seg.paragraphs[j].end)])
                                    for j in u.paragraphs
                                    if max(x,seg.paragraphs[j].start)<min(y,seg.paragraphs[j].end))
                        paras = [j for j in u.paragraphs if seg.paragraphs[j].end>x and seg.paragraphs[j].start<y]
                        hits.append({"unit":i,"start":doc.to_original(x),"end":doc.to_original(y),
                                     "chars":chars,"score":fine,"paragraphs":paras})
        if n%16 == 0:
            progress(.935+.04*(n+1)/count,"review",n+1,count)
    share = sum(h["chars"] for h in hits)/total
    summary["share_review"] = share
    summary["share_suspect"] = min(1, (summary.get("share_suspect") or 0)+share)
    return hits
