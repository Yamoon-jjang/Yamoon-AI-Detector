"""명령줄 실행.

  python -m ydetect analyze 파일들... [-o 결과폴더] [--sens normal] [--translation] [--lm 관찰모델 수행모델]
  python -m ydetect extract 라벨폴더 -o features.csv [--lm ...]   (사람/·AI/·혼합/ 하위 폴더)
  python -m ydetect calibrate features.csv -o profiles/my.json [--holdout 0.3]
  python -m ydetect eval 라벨폴더 [--profile ...] [--lm ...]      (탐지율·오판율·AUROC 보고)
  python -m ydetect train-ngram 사람글폴더 [-o profiles/ngram_human.pkl.gz]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys

from .pipeline import Analyzer, Options
from .report import render, write_json

LABEL_DIRS = {"사람": 0, "human": 0, "AI": 1, "ai": 1, "혼합": 2, "mixed": 2}


def _files(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.txt"), recursive=True))
            out += sorted(glob.glob(os.path.join(p, "**", "*.epub"), recursive=True))
        else:
            out += glob.glob(p) or [p]
    return out


def _labeled(root: str) -> list[tuple[str, int, str]]:
    """라벨 폴더 → (파일, 라벨, 작가 묶음 키). 작가 키는 파일 이름의 '작가__' 접두어 또는 파일 이름."""
    out = []
    for d, lab in LABEL_DIRS.items():
        sub = os.path.join(root, d)
        if os.path.isdir(sub):
            for f in _files([sub]):
                base = os.path.basename(f)
                author = base.split("__")[0] if "__" in base else os.path.splitext(base)[0]
                out.append((f, lab, author))
    return out


def _make_lm(args):
    if not getattr(args, "lm", None):
        return None
    from .signals.lm import TransformersProvider
    return TransformersProvider(args.lm[0], args.lm[1], max_tokens=args.max_tokens)


def cmd_analyze(args):
    from .reader import DecodeError
    an = Analyzer(Options(sensitivity=args.sens, translation_mode=args.translation,
                          profile_path=args.profile or Options().profile_path), _make_lm(args))
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for f in _files(args.files):
        try:
            res, doc = an.analyze_file(f, encoding=args.encoding)
        except DecodeError as e:
            print(f"{f}: {e}", file=sys.stderr)
            return 1
        stem = os.path.splitext(os.path.basename(f))[0]
        write_json(res, os.path.join(args.out, stem + ".판독.json"))
        with open(os.path.join(args.out, stem + ".판독.html"), "w", encoding="utf-8") as fh:
            fh.write(render(res, doc.original))
        s = res["summary"]
        rows.append((os.path.basename(f), res["stats"]["chars"], s["prob"], s["verdict_ko"]))
        print(f"{os.path.basename(f)}\t{res['stats']['chars']:,}자\t"
              f"{'-' if s['prob'] is None else round(s['prob'] * 100)}%\t{s['verdict_ko']}\t({res['stats']['seconds']}초)")
    with open(os.path.join(args.out, "파일목록.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["파일", "글자 수", "AI 가능성", "판정"])
        for r in rows:
            w.writerow([r[0], r[1], "" if r[2] is None else round(r[2], 4), r[3]])


def cmd_extract(args):
    an = Analyzer(Options(signals=("C", "F", "A", "B", "D", "E")), _make_lm(args))
    items = _labeled(args.folder)
    keys: list[str] = []
    rows: list[dict] = []
    for f, lab, author in items:
        res, _ = an.analyze_file(f)
        for u in res["units"]:
            if u["verdict"] == "unknown":
                continue
            r = {"file": os.path.basename(f), "author": author, "label": lab, "chars": u["chars"]}
            r.update(u["features"])
            rows.append(r)
            for k in u["features"]:
                if k not in keys:
                    keys.append(k)
        print(f"  {os.path.basename(f)}: 단위 {len(res['units'])}")
    with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "author", "label", "chars"] + keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"특징값 {len(rows)}행 저장: {args.out}")


def _split_by_author(rows, holdout, seed=7):
    authors = sorted({r["author"] for r in rows})
    random.Random(seed).shuffle(authors)
    k = max(1, int(len(authors) * holdout)) if holdout > 0 else 0
    test_auth = set(authors[:k])
    return [r for r in rows if r["author"] not in test_auth], [r for r in rows if r["author"] in test_auth]


class _LogReg:
    """L2 규제 로지스틱 회귀(뉴턴법), 클래스 균형 가중치. scikit-learn 없이 numpy만 사용."""

    def __init__(self, C=0.5, iters=50):
        self.C, self.iters = C, iters

    def fit(self, X, y):
        import numpy as np
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        cw = {c: n / (2.0 * max(1, (y == c).sum())) for c in (0, 1)}
        sw = np.array([cw[int(v)] for v in y])
        w = np.zeros(d + 1)
        lam = 1.0 / self.C
        reg = np.eye(d + 1) * lam
        reg[0, 0] = 0.0
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
            g = Xb.T @ (sw * (p - y)) + reg @ w
            H = (Xb * (sw * p * (1 - p))[:, None]).T @ Xb + reg
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.intercept_ = np.array([w[0]])
        self.coef_ = np.array([w[1:]])
        return self

    def predict_proba(self, X):
        import numpy as np
        z = np.clip(X @ self.coef_[0] + self.intercept_[0], -30, 30)
        p = 1 / (1 + np.exp(-z))
        return np.stack([1 - p, p], axis=1)


def cmd_calibrate(args):
    import numpy as np
    LogisticRegression = _LogReg
    with open(args.features, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    rows = [r for r in rows if r["label"] in ("0", "1")]       # 혼합은 보정에서 제외, 검증에만
    base = json.load(open(args.base, encoding="utf-8"))
    train, test = _split_by_author(rows, args.holdout)
    if {r["label"] for r in train} != {"0", "1"} or (test and {r["label"] for r in test} != {"0", "1"}):
        print("보정 중단: 학습·보류 세트 각각 사람/AI 자료가 필요합니다. 작가별 자료를 늘리세요.", file=sys.stderr)
        return 1
    # 특징 선택 및 결측값 대체 기준은 학습 자료에서만 계산한다. 보류 세트 유출 방지.
    feats = [k for k in base["features"] if train and k in train[0]
             and sum(1 for r in train if r.get(k) not in (None, "", "None")) >= max(2, len(train) // 2)]
    if not feats:
        print("보정 중단: 충분한 유효 특징이 없습니다.", file=sys.stderr)
        return 1
    med = {}
    for k in feats:
        vals = sorted(float(r[k]) for r in train if r.get(k) not in (None, "", "None"))
        med[k] = sum(vals) / len(vals)
    val = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "None") else med[k]
    X = np.array([[val(r, k) for k in feats] for r in train])
    y = np.array([int(r["label"]) for r in train])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(C=args.C).fit((X - mu) / sd, y)
    prof = dict(base)
    prof["profile_id"] = args.name
    prof["calibrated"] = True
    prof["note"] = f"사람·AI 판정 단위 {len(train)}개(작가 {len({r['author'] for r in train})}명)로 보정. 보류 {len(test)}개."
    prof["intercept"] = float(clf.intercept_[0])
    prof["features"] = {k: {"mu": float(m), "sd": float(s), "w": float(w)}
                        for k, m, s, w in zip(feats, mu, sd, clf.coef_[0])}
    # 엄격 기준: 학습 사람 글 오판율 1% 이하가 되는 확률값
    p_tr = clf.predict_proba((X - mu) / sd)[:, 1]
    hum = np.sort(p_tr[y == 0])
    if len(hum):
        q99 = float(hum[min(len(hum) - 1, int(len(hum) * 0.99))])
        q95 = float(hum[min(len(hum) - 1, int(len(hum) * 0.95))])
        prof["thresholds"] = {"strict": {"ai": max(0.5, q99), "mixed": max(0.4, q95)},
                              "normal": {"ai": max(0.5, (q99 + q95) / 2), "mixed": max(0.35, q95 * 0.8)},
                              "lenient": {"ai": max(0.45, q95), "mixed": 0.3}}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(prof, fh, ensure_ascii=False, indent=1)
    print(f"보정 프로필 저장: {args.out} (특징 {len(feats)}개)")
    if test:
        Xt = np.array([[val(r, k) for k in feats] for r in test])
        yt = np.array([int(r["label"]) for r in test])
        pt = clf.predict_proba((Xt - mu) / sd)[:, 1]
        _print_metrics(yt, pt, prof["thresholds"]["normal"]["ai"], "보류 세트(작가 분리)")


def _auroc(y, p):
    """정렬로 계산하는 AUROC(같은 점수는 0.5로 셈). 모든 쌍 비교와 결과가 같고 훨씬 빠르다."""
    pos = sum(1 for t in y if t == 1)
    neg = len(y) - pos
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(p)), key=lambda i: p[i])
    rank_sum, i = 0.0, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        rank_sum += sum(avg for k in range(i, j + 1) if y[order[k]] == 1)
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def _tpr_at_fpr(y, p, fpr=0.01):
    neg = sorted((q for q, t in zip(p, y) if t == 0), reverse=True)
    pos = [q for q, t in zip(p, y) if t == 1]
    if not neg or not pos:
        return float("nan"), None
    k = int(len(neg) * fpr)
    th = neg[k] if k < len(neg) else neg[-1]
    return sum(1 for q in pos if q > th) / len(pos), th


def _print_metrics(y, p, th, title):
    y, p = list(y), list(p)
    n0, n1 = y.count(0), y.count(1)
    fp = sum(1 for q, t in zip(p, y) if t == 0 and q >= th)
    tp = sum(1 for q, t in zip(p, y) if t == 1 and q >= th)
    t1, th1 = _tpr_at_fpr(y, p, 0.01)
    print(f"[{title}] 사람 {n0} · AI {n1}")
    print(f"  AUROC {_auroc(y, p):.3f}")
    print(f"  기준 {th:.2f}: 사람 글 오판율 {fp / max(1, n0):.1%}, AI 글 탐지율 {tp / max(1, n1):.1%}")
    print(f"  오판율 1%일 때 탐지율 {t1:.1%}" + (f" (기준 {th1:.3f})" if th1 is not None else ""))


def cmd_eval(args):
    """정확도 시험(명령줄). 앱 화면의 [정확도 시험]과 같은 기준: 판정이 AI·혼합이면 'AI로 봤다'로 센다.
    AUROC는 화면의 큰 숫자(AI 문체 의심도)로 계산한다. 판정 불가는 빼지 않고 따로 센다."""
    an = Analyzer(Options(sensitivity=args.sens, profile_path=args.profile or Options().profile_path), _make_lm(args))
    rows = []
    from .reader import DecodeError
    for f, lab, author in _labeled(args.folder):
        try:
            res, _ = an.analyze_file(f)
        except DecodeError as e:
            rows.append((os.path.basename(f), lab, None, "decode_error", "읽기 오류: " + str(e)))
            continue
        sm = res["summary"]
        rows.append((os.path.basename(f), lab, sm.get("ai_rate"), sm["verdict"], sm["verdict_ko"]))
    judged = [r for r in rows if r[3] not in ("unknown", "not_korean", "decode_error")]
    flagged = lambda r: r[3] in ("ai", "mixed")
    hum = [r for r in judged if r[1] == 0]
    ai = [r for r in judged if r[1] == 1]
    mix = [r for r in judged if r[1] == 2]
    errors = sum(r[3] == "decode_error" for r in rows)
    print(f"[문서 단위 · 화면과 같은 판정] 사람 {len(hum)}편 · AI {len(ai)}편 · 혼합 {len(mix)}편 · 판정 불가 {len(rows)-len(judged)-errors}편 · 읽기 오류 {errors}편 · 판단 유보 {sum(r[3] == 'uncertain' for r in rows)}편")
    for k, label in ((0, "사람"), (1, "AI"), (2, "혼합")):
        n = sum(r[1] == k for r in rows)
        if n:
            print(f"  {label} 판독 성공 범위: {sum(r[1] == k for r in judged)}/{n}")
    print(f"  사람 글 오판율(AI·혼합으로 판정): {sum(map(flagged, hum)) / len(hum):.3f}" if hum else "  사람 글 오판율: 계산 불가")
    print(f"  AI 글 탐지율(AI·혼합으로 판정): {sum(map(flagged, ai)) / len(ai):.3f}" if ai else "  AI 글 탐지율: 계산 불가")
    if mix:
        print(f"  혼합 글 찾아냄: {sum(map(flagged, mix)) / len(mix):.3f}")
    y = [0] * len(hum) + [1] * len(ai)
    p = [r[2] or 0.0 for r in hum + ai]
    au = _auroc(y, p)
    print(f"  AUROC(문체 의심도): {au:.3f}" if au == au else "  AUROC: 계산 불가(사람·AI 글이 모두 있어야 함)")
    if len(hum) < 300:
        print(f"  ※ 사람 글 {len(hum)}편: 오판율 1% 이하를 말하려면 300편 이상 필요(오판 0건 기준)")
    wrong = [r for r in rows if (r[1] == 0 and flagged(r)) or r[3] in ("uncertain", "unknown", "not_korean", "decode_error") or (r[1] in (1, 2) and not flagged(r))]
    if wrong:
        print("  틀린 판정 또는 판단 유보:")
        for r in wrong[:30]:
            print(f"    {({0: '사람', 1: 'AI', 2: '혼합'})[r[1]]}\t{r[4]}\t{'-' if r[2] is None else round(r[2] * 100)}\t{r[0]}")
    if args.out:
        with open(args.out, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["파일", "라벨", "AI 문체 의심도", "판정"])
            for r in rows:
                w.writerow([r[0], {0: "사람", 1: "AI", 2: "혼합"}[r[1]], "" if r[2] is None else round(r[2], 4), r[4]])


def cmd_train_ngram(args):
    from .reader import read_document
    from .signals.ngram import CharTrigramLM
    m = CharTrigramLM()
    m.train(read_document(f).text for f in _files([args.folder]))
    m.save(args.out)
    print(f"n-gram 모델 저장: {args.out} (글자 {m.total:,}개)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ydetect", description="야문 AI 문장 판독기 엔진")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def lm_args(p):
        p.add_argument("--lm", nargs=2, metavar=("관찰모델", "수행모델"), help="Hugging Face 모델 이름 또는 폴더(같은 계열 기본형·대화형)")
        p.add_argument("--max-tokens", type=int, default=512)

    a = sub.add_parser("analyze")
    from .reader import ENCODINGS
    a.add_argument("files", nargs="+")
    a.add_argument("--encoding", default="auto", choices=ENCODINGS)
    a.add_argument("-o", "--out", default="판독결과")
    a.add_argument("--sens", default="normal", choices=["strict", "normal", "lenient"])
    a.add_argument("--translation", action="store_true", help="번역 소설: 번역투를 AI 점수에서 뺌")
    a.add_argument("--profile")
    lm_args(a)
    a.set_defaults(fn=cmd_analyze)

    e = sub.add_parser("extract")
    e.add_argument("folder")
    e.add_argument("-o", "--out", default="features.csv")
    lm_args(e)
    e.set_defaults(fn=cmd_extract)

    c = sub.add_parser("calibrate")
    c.add_argument("features")
    c.add_argument("-o", "--out", default=os.path.join("profiles", "calibrated.json"))
    c.add_argument("--base", default=Options().profile_path)
    c.add_argument("--name", default="calibrated")
    c.add_argument("--holdout", type=float, default=0.3)
    c.add_argument("-C", type=float, default=0.5)
    c.set_defaults(fn=cmd_calibrate)

    v = sub.add_parser("eval")
    v.add_argument("folder")
    v.add_argument("--profile")
    v.add_argument("--sens", default="normal", choices=["strict", "normal", "lenient"])
    v.add_argument("-o", "--out")
    lm_args(v)
    v.set_defaults(fn=cmd_eval)

    n = sub.add_parser("train-ngram")
    n.add_argument("folder")
    n.add_argument("-o", "--out", default=os.path.join("profiles", "ngram_human.pkl.gz"))
    n.set_defaults(fn=cmd_train_ngram)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
