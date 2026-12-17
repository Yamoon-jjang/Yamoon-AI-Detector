"""필수 회귀 시험. 실행: python tests/run_tests.py
오래 걸리는 시험은 넣지 않는다. 판정 규칙을 고친 뒤 이 시험이 모두 통과해야 한다."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ydetect.pipeline import Analyzer, Options  # noqa: E402
from ydetect.reader import document_from_text  # noqa: E402
from ydetect.signals import lm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
results = []


def check(name, cond, detail=""):
    results.append(cond)
    print(("통과 " if cond else "실패 ") + name + (f"  ({detail})" if detail else ""))


an = Analyzer()

# 1. 대사 안의 챗봇 말투는 직접 증거가 아니다
t = '점원이 웃으며 말했다. "더 필요한 거 있으시면 말씀해 주세요. 도움이 되셨길 바랍니다!" 나는 고개를 끄덕이고 가게를 나왔다.\n\n' * 8
r = an.analyze_document(document_from_text(t))
check("대사 안 챗봇 말투 제외", r["summary"]["direct_evidence"] == 0)

# 2. 서술의 챗봇 맺음말은 직접 증거
t = ("그녀는 창밖을 보았다. 비가 그쳤다.\n\n" * 10) + "도움이 되셨길 바랍니다!"
r = an.analyze_document(document_from_text(t))
check("서술 챗봇 말투 = 직접 증거", r["summary"]["direct_evidence"] >= 1 and r["summary"]["verdict"] == "ai")

# 3. 제로폭 문자가 있어도 위치는 원본 기준
orig = "그는​ 숨을​ 깊이 들이켰다. 정적이 흘렀다.\n\n" * 12
doc = document_from_text(orig)
r = an.analyze_document(doc)
ex = [e for tr in r["traces"] for e in tr["examples"]][0]
check("제로폭 원본 위치 보정", orig[ex["start"]:ex["end"]].replace("​", "") == ex["text"])
check("원본 글 불변", doc.original == orig)

# 4. 회차 분할
t = "\n\n".join(f"제{i}화 시작\n\n" + ("그는 길을 걸었다. 바람이 불었다. 개가 짖었다.\n\n" * 6) for i in range(1, 4))
r = an.analyze_document(document_from_text(t))
check("회차 분할", [c["title"] for c in r["chapters"]] == ["제1화 시작", "제2화 시작", "제3화 시작"])

# 5. 번역 소설 설정은 번역투를 AI 점수에서 뺀다
t = "그것은 그에게 있어서 중요한 문제에 대해 생각하게 했다. 그는 그 사실을 통해 많은 것을 알게 되었다.\n\n" * 8
a1 = Analyzer(Options(translation_mode=False)).analyze_document(document_from_text(t))
a2 = Analyzer(Options(translation_mode=True)).analyze_document(document_from_text(t))
# (1.0.5부터 번역투 흔적은 늘 재고, 번역 소설 설정이면 점수 계산에서만 뺀다)
check("번역 소설 설정", a1["units"][0]["contributions"].get("F_translationese", 0) > 0
      and "F_translationese" not in a2["units"][0]["contributions"]
      and a2["summary"].get("alt_rate") is not None)

# 6. 짧은 글은 판정 불가
r = an.analyze_document(document_from_text("짧은 글입니다."))
check("짧은 글 판정 불가", r["summary"]["verdict"] == "unknown")

# 7. 시험 샘플 두 개의 방향
legacy = Analyzer(Options(min_unit_chars=300))  # synthetic style fixtures, not verified human authorship
ra, _ = legacy.analyze_file(os.path.join(HERE, "samples", "ai_style.txt"))
rh, _ = legacy.analyze_file(os.path.join(HERE, "samples", "human_style.txt"))
check("기존 흔적 루틴: 문체 모사 샘플 방향(AI > 사람)", ra["summary"]["prob"] > rh["summary"]["prob"],
      f"{ra['summary']['prob']:.2f} / {rh['summary']['prob']:.2f}")

# 8. 언어모델 신호 수식: 잘 맞히는 모델일수록 Binoculars↓ Fast-DetectGPT↑
vocab = "가나다라마바사아자차카타파하 ."
txt = "가나다라 마바사아 자차카타 파하가나 다라마바. " * 6
hi = lm.compute_unit(lm.FakeProvider(vocab, True, 1), txt)
lo = lm.compute_unit(lm.FakeProvider(vocab, False, 1), txt)
check("언어모델 신호 방향", hi["A_binoculars"] < lo["A_binoculars"] and hi["B_fastdetect"] > lo["B_fastdetect"])
st = lm.token_stats(np.zeros((4, 5)), np.zeros((4, 5)), np.array([0, 1, 2, 3]))
check("균등분포 엔트로피 = log V", abs(st.entropy[0] - np.log(5)) < 1e-9)

print(f"\n{sum(results)}/{len(results)} 통과")
sys.exit(0 if all(results) else 1)
