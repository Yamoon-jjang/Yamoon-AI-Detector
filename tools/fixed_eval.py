"""고정 기준 글 몇 편으로 판독 결과가 엉뚱한 방향으로 바뀌지 않았는지 보는 점검 도구(학습용 아님).
사용: python tools/fixed_eval.py <폴더>  — 파일 이름이 human_ 으로 시작하면 사람 글, aitr_ 은 AI 번역 글."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ydetect.pipeline import Analyzer, Options
from ydetect.nlp import warm_up

def main(folder, sens="normal"):
    warm_up()
    an = Analyzer(Options(sensitivity=sens))
    rows = {}
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".txt") or not fn.startswith(("human_", "aitr_", "ai_")):
            continue
        t = time.time()
        r, _ = an.analyze_file(os.path.join(folder, fn))
        s, st = r["summary"], r["stats"]
        us = [u for u in r["units"] if u["verdict"] != "unknown"]
        tot = sum(u["chars"] for u in us) or 1
        share = {v: round(sum(u["chars"] for u in us if u["verdict"] == v) / tot * 100, 1) for v in ("ai", "mixed", "human")}
        contrib = {}
        for u in us:
            for k, v in u["contributions"].items():
                contrib[k] = contrib.get(k, 0) + v * u["chars"] / tot
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6]
        rows[fn] = dict(verdict=s["verdict"], rate=round((s.get("ai_rate") or 0) * 100, 1),
                        engine=round((s["prob"] or 0) * 100, 1), share=share, chapters=st["chapters"],
                        units=len(r["units"]), secs=round(time.time() - t, 1),
                        top={k: round(v, 2) for k, v in top})
        print(fn, json.dumps(rows[fn], ensure_ascii=False))
    return rows

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "normal")
