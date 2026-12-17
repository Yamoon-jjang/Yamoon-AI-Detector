"""야문 AI 문장 판독기 시작 파일. 실행용 exe가 runtime\\pythonw.exe로 이 파일을 실행한다.
로컬 서버를 띄우고 Edge 앱 창(주소창 없는 창)으로 화면을 연다."""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Windows: 확장 모듈(numpy·kiwi 등)이 쓰는 DLL 폴더를 명시적으로 알려 준다
if sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
    for sub in ("", "DLLs", os.path.join("Library", "bin"), os.path.join("Library", "mingw-w64", "bin")):
        d = os.path.join(sys.base_prefix, sub)
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass

instance = None
open_window = "--no-window" not in sys.argv
try:
    if open_window and sys.platform.startswith("win"):
        from ydetect.instance import Instance, acquire_or_focus
        instance = Instance()
        if not acquire_or_focus(instance):
            sys.exit(0)
    from ydetect.server import main
    main(open_window=open_window)
except Exception:
    home = os.path.dirname(HERE) if os.path.basename(HERE).lower() == "app" else HERE
    with open(os.path.join(home, "오류기록.txt"), "a", encoding="utf-8") as f:
        f.write(traceback.format_exc() + "\n")
    if sys.platform.startswith("win"):
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "시작하지 못했습니다. 오류기록.txt를 보세요.", "야문 AI 문장 판독기", 0x10)

finally:
    if instance is not None:
        instance.close()
