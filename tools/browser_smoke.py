"""Optional real Chromium/Edge UI regression: python tools/browser_smoke.py --channel msedge.
For portable validation use --app-dir <app> --python <runtime/python.exe>.
"""
import argparse
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright

def check_windows(page):
    """옵션·정보·비우기 창, 테마, 파일 목록 단추, 안내, 낮은 창에서의 판독 단추."""
    shown=lambda i:page.evaluate("i=>document.getElementById(i).classList.contains('show')",i)
    page.locator("#bBack").click()
    page.locator("#bAbout").click()
    assert page.locator("#abVer").inner_text() in page.locator("#aboutVer").inner_text()
    assert page.locator("#abBuild").inner_text()
    box=page.locator("#mAbout .mbox").bounding_box()
    assert round(box["width"])==480 and 440<=box["height"]<=530,box
    assert page.evaluate("(()=>{const a=document.querySelector('.ab');return a.scrollHeight<=a.clientHeight+1})()"),"정보 창 글이 잘림"
    page.keyboard.press("Enter")
    assert not shown("mAbout")
    page.locator("#bOpt").click()
    page.wait_for_function("document.querySelector('#outStat').textContent.includes('파일')")
    assert page.locator("#aboutOut").inner_text()
    page.locator("#bClearOut").click()
    page.wait_for_function("document.getElementById('mClear').classList.contains('show')")
    assert "판독목록_*.csv" in page.locator("#mClear").inner_text()
    page.keyboard.press("Escape")
    assert shown("mOpt") and not shown("mClear")
    page.locator("#bEval").click()
    page.wait_for_function("document.getElementById('mEval').classList.contains('show')")
    page.locator("#mEval [data-close]").click()
    assert not shown("mEval") and not shown("mOpt")
    for key in ("paper","slate","dark","contrast","light"):
        page.locator("#bTheme").click()
        page.locator(f'[data-th="{key}"]').click()
        page.wait_for_function("k=>ST.settings.theme===k",arg=key)
        assert page.evaluate("document.querySelector('meta[name=theme-color]').content===getComputedStyle(document.documentElement).getPropertyValue('--bar').trim()")
    page.locator("#inFile").set_input_files({"name":"표.docx","mimeType":"application/octet-stream","buffer":b"x"})
    page.wait_for_function("document.querySelector('#toast').textContent.includes('TXT')")
    page.set_viewport_size({"width":1240,"height":620})
    b=page.locator("#bRun").bounding_box()
    assert b["y"]+b["height"]<=620,b
    page.set_viewport_size({"width":1280,"height":900})
    # 주기적 갱신(0.7초) 사이에 눌러도 × 단추가 듣는다
    n=page.evaluate("ST.jobs.length")
    x=page.locator("#files .x").first.bounding_box()
    page.mouse.move(x["x"]+6,x["y"]+8);page.mouse.down();page.wait_for_timeout(900);page.mouse.up()
    page.wait_for_function("n=>ST.jobs.length===n-1",arg=n)
    # 모두 비우기까지
    page.locator("#bOpt").click()
    page.wait_for_function("!document.querySelector('#bClearOut').disabled")
    page.locator("#bClearOut").click()
    page.wait_for_function("document.getElementById('mClear').classList.contains('show')")
    page.locator("#bClearYes").click()
    page.wait_for_function("document.querySelector('#outStat').textContent.includes('없음')")
    page.locator("#bOptClose").click()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--app-dir",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--python",default=sys.executable)
    parser.add_argument("--channel")
    parser.add_argument("--executable")
    parser.add_argument("--screenshots",type=Path)
    args=parser.parse_args()
    src=args.app_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="yad-ui-test-") as temp:
        root=Path(temp)/"app"
        root.mkdir()
        for d in ("ydetect","web","data","profiles"):
            shutil.copytree(src/d,root/d,ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(src/"run_gui.py",root)
        env=dict(os.environ,YDETECT_WORKERS="2",PYTHONUTF8="1")
        proc=subprocess.Popen([args.python,str(root/"run_gui.py"),"--no-window"],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            lines=queue.Queue()
            threading.Thread(target=lambda:lines.put(proc.stdout.readline()),daemon=True).start()
            url=lines.get(timeout=60).strip()
            assert url.startswith("http://127.0.0.1:"),url
            with sync_playwright() as pw:
                kw={"headless":True,"args":["--no-sandbox"]}
                if args.channel: kw["channel"]=args.channel
                if args.executable: kw["executable_path"]=args.executable
                browser=pw.chromium.launch(**kw)
                page=browser.new_page(viewport={"width":1280,"height":900})
                errors=[]
                page.on("pageerror",lambda e:errors.append(str(e)))
                page.goto(url)
                page.wait_for_function("document.querySelector('#ver').textContent.startsWith('v1.')")
                text=("🚪 나는 창고의 문을 열었다. 그는 숨을 깊이 들이켰다. 바람이 내 얼굴을 스쳤다.\r\n\r\n"*12)
                page.locator("#inFile").set_input_files({"name":"한글 %20 시험.txt","mimeType":"text/plain","buffer":text.encode("utf-16-be")})
                page.wait_for_selector("#encSelect",state="visible")
                page.locator("#encSelect").select_option("utf-8")
                page.wait_for_function("ST.jobs[0].encoding_override==='utf-8'")
                page.locator("#bRun").click()
                page.wait_for_function("ST.jobs.length===1 && ST.jobs[0].state==='error'",timeout=60000)
                page.wait_for_selector("#encErr",state="visible")
                assert "인코딩" in page.locator("#encErr").inner_text()
                page.locator("#encSelect").select_option("auto")
                page.wait_for_function("ST.jobs[0].encoding_override==='auto'")
                if args.screenshots:
                    args.screenshots.mkdir(parents=True,exist_ok=True)
                    page.wait_for_timeout(3500)
                    page.screenshot(path=str(args.screenshots/"encoding.png"))
                page.locator("#bRun").click()
                page.wait_for_function("ST.jobs[0].state==='done'",timeout=60000)
                page.wait_for_selector("#result",state="visible",timeout=30000)
                assert "utf-16-be" in page.locator("#rMeta").inner_text()
                assert "한글 %20 시험.txt" in page.locator("#rName").inner_text()
                assert "🚪" in page.locator("#paras").inner_text()
                assert page.locator("#paras .mk").nth(0).inner_text()=="🚪"
                assert page.locator("#paras .mk").nth(1).inner_text()=="숨을 깊이 들이켰"
                assert "판독 범위" in page.locator("#vChk").inner_text()
                if args.screenshots:
                    page.wait_for_timeout(3500)
                    page.screenshot(path=str(args.screenshots/"result.png"))
                page.locator('#tabs button[data-t="metric"]').click()
                assert "띄어쓰기 위치 차이" in page.locator("#view").inner_text()
                page.locator('#tabs button[data-t="doc"]').click()
                page.locator("#bBack").click()
                page.locator("#inFile").set_input_files({"name":"일본어.txt","mimeType":"text/plain","buffer":("これは日本語の小説です。"*20).encode("shift-jis")})
                page.wait_for_function("ST.jobs.length===2")
                page.locator("#files .fi").filter(has_text="일본어.txt").click()
                page.locator("#encSelect").select_option("shift-jis")
                page.wait_for_function("ST.jobs.find(j=>j.name==='일본어.txt').encoding_override==='shift-jis'")
                # New exact-span rendering and filter. The style mimic is an
                # old synthetic fixture, NOT a human-authorship ground truth.
                page.locator("#inFile").set_input_files({"name":"정밀 범위 시험.txt","mimeType":"text/plain","buffer":("🚪 "+(Path(__file__).resolve().parents[1]/"tests/samples/human_style.txt").read_text(encoding="utf-8")).encode("utf-8")})
                page.wait_for_function("ST.jobs.length===3")
                page.locator("#files .fi").filter(has_text="정밀 범위 시험.txt").click()
                page.locator("#bRun").click()
                page.wait_for_function("ST.jobs.some(j=>j.name==='정밀 범위 시험.txt' && j.state==='done')",timeout=60000)
                page.wait_for_function("!ST.running",timeout=60000)
                page.evaluate("openResult(ST.jobs.find(j=>j.name==='정밀 범위 시험.txt').id)")
                page.wait_for_selector("#paras .fineReview",timeout=30000)
                assert page.evaluate("""() => {
                  const hs=res.review_ranges;return hs.length>0 && hs.every(h=>h.paragraphs.every(i=>!res.paragraphs[i].excluded)) &&
                  [...document.querySelectorAll('#paras .fineReview')].every(el=>el.textContent.length>0)
                }""")
                page.locator("label.sw:has(#onlySus)").click()
                assert page.locator("#paras .fineReview").count()>0
                assert page.evaluate("""() => [...document.querySelectorAll('#paras .para')].every(el => isSus(res,res.paragraphs[+el.id.slice(1)],res.units[+el.dataset.u]))""")
                page.locator("label.sw:has(#noCol)").click()
                assert page.locator("#paras .fineReview").count()>0
                page.locator('#tabs button[data-t="sum"]').click()
                assert "정밀 검토" in page.locator("#view").inner_text()
                check_windows(page)
                assert not errors,errors
                browser.close()
                print("PASS: error recovery, Korean/astral text and highlights, metrics, per-file encoding, exact review spans, filter, browser JS, windows, themes, list clicks")
        finally:
            proc.terminate()
            proc.wait(timeout=15)
if __name__=="__main__":
    main()
