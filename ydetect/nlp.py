"""형태소 분석기(Kiwi) 공용 인스턴스. 모델을 한 번만 불러 모든 모듈이 같이 쓴다."""
from __future__ import annotations

import os
import threading

_kiwi = None
_lock = threading.Lock()


def get_kiwi():
    global _kiwi
    if _kiwi is None:
        with _lock:
            if _kiwi is None:
                from kiwipiepy import Kiwi
                _kiwi = Kiwi(num_workers=worker_count())
    return _kiwi


def worker_count() -> int:
    """형태소 분석에 쓸 CPU 코어 수. 화면과 [판독 중지]가 바로 반응하도록 1개는 남긴다.
    코어가 1~2개뿐인 PC에서는 1(한 줄로 처리)이 되어 예전 방식과 같다."""
    if os.environ.get("YDETECT_WORKERS", "").isdigit():      # 시험용으로 코어 수를 정할 때
        return max(1, int(os.environ["YDETECT_WORKERS"]))
    n = os.cpu_count() or 1
    return max(1, min(16, n - 1))


def warm_up():
    """앱 시작 때 뒤에서 미리 불러 두면 [판독] 직후 대기가 줄어든다."""
    k = get_kiwi()
    k.tokenize("미리 불러 둡니다.")
    k.split_into_sents("미리. 불러 둡니다.")
