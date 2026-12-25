"""테마 색 정의 + 글자 대비 검사(웹 접근성 기준 WCAG). 실행하면 web/themes.css를 만든다.
기준에 못 미치는 글자색은 기준을 넘을 때까지 자동으로 진하게(밝은 테마)·밝게(어두운 테마) 고친다."""
import os, sys

# 청회색·미색·어두운 색은 야문 클린리더·파일 정리기·Novel Translator와 같은 값(각 앱의 Skin 표)이다.
#   edge 단추 테두리, bar 창 제목줄, btn/btnfg 주 단추, src·dst 상자 머리(글 넣기 / 결과), h1~h4 작은 머리
THEMES = {
  "light": dict(name="청회색", dark=False, bg="#eceff8", card="#ffffff", soft="#f7f9fd", soft2="#e1e6f1",
      line="#cbd2e0", line2="#b7c0d2", edge="#8c96a9", ink="#1b2130", sub="#566076", mute="#5e687c",
      pri="#2e62c4", pri2="#dce7fa", sel="#dce7fa", seal="#c23b2e", bar="#3d5486", btn="#2e62c4", btnh="#2654ac", btnfg="#ffffff",
      src="#e0e9fa", dst="#dff2e8", h1="#d0e0ff", h2="#d5eedf", h3="#e4dbff", h4="#f9e6cd",
      ai="#b23a34", ai2="#f9e7e5", mid="#a65c08", mid2="#fbeedc", hu="#1e7a52", hu2="#dff2e8"),
  "paper": dict(name="미색", dark=False, bg="#f1ebdd", card="#fffdf6", soft="#f9f5ea", soft2="#e8dfca",
      line="#d9cfb8", line2="#c8bb9c", edge="#9c8f73", ink="#2b2418", sub="#6a5e48", mute="#70644e",
      pri="#8a5a16", pri2="#efe2c2", sel="#efe2c2", seal="#b8392c", bar="#6b5638", btn="#8a5a16", btnh="#764c10", btnfg="#ffffff",
      src="#e6e6e0", dst="#e2ead3", h1="#d3e2f5", h2="#d8e9d0", h3="#e6daf5", h4="#f4ddb8",
      ai="#ad3a2e", ai2="#f6e2d8", mid="#9a5208", mid2="#f7e6c6", hu="#1e7a52", hu2="#e2ead3"),
  "slate": dict(name="하늘색", dark=False, bg="#e6eff5", card="#fbfdfe", soft="#f1f7fa", soft2="#d9e5ed",
      line="#c6d5e0", line2="#afc2d0", edge="#8499a9", ink="#122033", sub="#465668", mute="#526275",
      pri="#1b5884", pri2="#d5e7f3", sel="#d5e7f3", seal="#c23b2e", bar="#2f5570", btn="#1b5884", btnh="#164a70", btnfg="#ffffff",
      src="#d8e8f3", dst="#dbefe6", h1="#cde2f2", h2="#d3ebdf", h3="#e0dcf5", h4="#f6e6cf",
      ai="#b23a34", ai2="#f7e6e5", mid="#9c5a05", mid2="#faeddb", hu="#14704a", hu2="#dbefe6"),
  "dark": dict(name="어두운 색", dark=True, bg="#1d212b", card="#2a303d", soft="#242935", soft2="#384052",
      line="#3b4354", line2="#525c72", edge="#78839a", ink="#e6eaf2", sub="#a7b1c4", mute="#98a3b8",
      pri="#8db4ff", pri2="#34425e", sel="#34425e", seal="#d96d64", bar="#35476e", btn="#8db4ff", btnh="#a5c4ff", btnfg="#111622",
      src="#2b3a57", dst="#263f36", h1="#2f4c80", h2="#2a4a3d", h3="#443a70", h4="#54422e",
      ai="#ff9a90", ai2="#4a2e33", mid="#f0b46e", mid2="#4a3b29", hu="#7fd3a8", hu2="#263f36"),
  "contrast": dict(name="고대비", dark=False, bg="#ffffff", card="#ffffff", soft="#f3f3f3", soft2="#d9d9d9",
      line="#7a7a7a", line2="#4d4d4d", edge="#1f1f1f", ink="#000000", sub="#111111", mute="#2e2e2e",
      pri="#0a3a8c", pri2="#dce6fa", sel="#dde7fb", seal="#b0261b", bar="#000000", btn="#0a3a8c", btnh="#062a68", btnfg="#ffffff",
      src="#dce6fa", dst="#dcf2e4", h1="#dce6fa", h2="#dcf2e4", h3="#e9e2fb", h4="#fdecd5",
      ai="#a40000", ai2="#fde3e3", mid="#7a4100", mid2="#fdecd5", hu="#005c28", hu2="#dcf2e4"),
}
HEADS = ("src", "dst", "h1", "h2", "h3", "h4")
# 판정·진행 표시처럼 흰 글자를 얹는 '진한 바탕색' (어두운 테마에서도 흰 글자가 읽히게 따로 둔다)
SOLID = {"pri": "#2e62c4", "ai": "#b23a34", "mid": "#a65c08", "hu": "#1e7a52"}
SOLID_THEME = {"slate": {"pri": "#1b5884"}, "paper": {"pri": "#8a5a16"}, "contrast": {"pri": "#0a3a8c", "ai": "#a40000", "mid": "#6e3b00", "hu": "#005c28"},
               "dark": {"pri": "#4a6db5"}}
# 흔적 범주 색(배지 바탕, 흰 글자)
CAT = {"chatbot": "#c42a47", "novel_cliche": "#6d48c9", "translationese": "#b84a1c", "ai_idiom": "#8a6200",
       "connective": "#0e7472", "structure": "#246e95", "format": "#545b68", "hedge": "#356f40", "human": "#13734a"}


def _lin(c):
    c /= 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def lum(h):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def ratio(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def mix(a, b, t):
    a, b = a.lstrip("#"), b.lstrip("#")
    return "#" + "".join(f"{round(int(a[i:i+2],16)*(1-t)+int(b[i:i+2],16)*t):02x}" for i in (0, 2, 4))


def fix(col, backs, target=4.5, toward="#000000"):
    t = 0.0
    c = col
    while min(ratio(c, b) for b in backs) < target and t < 1:
        t += 0.02
        c = mix(col, toward, t)
    return c


def build():
    report, css = [], []
    for key, T in THEMES.items():
        T = {k: (v.lower() if isinstance(v, str) and v.startswith("#") else v) for k, v in T.items()}
        backs = [T["bg"], T["card"], T["soft"]]
        toward = "#ffffff" if T["dark"] else "#000000"
        # 글자로 쓰는 색: 바탕 세 가지 모두에서 4.5:1 이상
        for k in ("ink", "sub", "mute", "pri", "ai", "mid", "hu", "seal"):
            T[k] = fix(T[k], backs, 4.5, toward)
        # 상자 머리 위의 보조 글자도 4.5:1
        for k in ("sub", "mute"):
            T[k] = fix(T[k], [T[h] for h in HEADS] + [T["sel"]], 4.5, toward)
        # 연한 판정 바탕(ai2 등) 위의 판정 글자도 4.5:1
        for k in ("ai", "mid", "hu", "pri"):
            T[k] = fix(T[k], [T[k + "2"]] + backs, 4.5, toward)
        sol = dict(SOLID, **SOLID_THEME.get(key, {}))
        for k, v in sol.items():
            sol[k] = fix(v, ["#ffffff"], 4.5, "#000000")        # 흰 글자 4.5:1
        cats = {k: fix(v, ["#ffffff"], 4.5, "#000000") for k, v in CAT.items()}
        # 밑줄은 바탕에서 3:1 이상(글자가 아닌 표시)
        under = {k: fix(v, backs, 3.0, toward) for k, v in cats.items()}
        rows = {f"{k}/바탕": round(min(ratio(T[k], b) for b in backs), 2) for k in ("ink", "sub", "mute", "pri", "ai", "mid", "hu")}
        rows.update({f"흰글자/{k}": round(ratio("#ffffff", v), 2) for k, v in sol.items()})
        rows["머리/글자"] = round(min(ratio(T[k], T[h]) for k in ("ink", "sub", "mute") for h in HEADS), 2)
        rows["주 단추"] = round(min(ratio(T["btnfg"], T[k]) for k in ("btn", "btnh")), 2)
        rows["제목줄"] = round(ratio("#ffffff", T["bar"]), 2)
        tipbg, tipfg = (("#2b323d", "#f1f4f8") if T["dark"] else ("#1c2230", "#ffffff"))
        rows["말풍선 글자"] = round(ratio(tipbg, tipfg), 2)
        rows.update({"흰글자/범주최저": round(min(ratio("#ffffff", v) for v in cats.values()), 2),
                     "밑줄/바탕최저": round(min(min(ratio(v, b) for b in backs) for v in under.values()), 2)})
        report.append((key, T["name"], rows))
        vars_ = {**{k: v for k, v in T.items() if isinstance(v, str) and v.startswith("#")},
                 **{f"{k}-s": v for k, v in sol.items()},
                 **{f"cat-{k}": v for k, v in cats.items()}, **{f"catu-{k}": v for k, v in under.items()}}
        sel = ":root" if key == "light" else f':root[data-theme="{key}"]'
        css.append(sel + "{" + ";".join(f"--{k}:{v}" for k, v in vars_.items())
                   + f";--shadow:{'0 1px 2px rgba(0,0,0,.4),0 6px 20px rgba(0,0,0,.35)' if T['dark'] else '0 1px 2px rgba(20,30,50,.10),0 10px 30px rgba(20,30,50,.16)'}"
                   + f";--hl-ai:{'rgba(255,110,100,.16)' if T['dark'] else 'rgba(226,75,74,.18)'};--hl-ai2:{'rgba(255,150,120,.12)' if T['dark'] else 'rgba(240,153,123,.2)'}"
                   + f";--hl-mid:{'rgba(242,179,90,.14)' if T['dark'] else 'rgba(250,199,117,.25)'};color-scheme:{'dark' if T['dark'] else 'light'}"
                   # 공용 이름(본문 글자색 별칭)·모서리, 말풍선은 테마 바탕과 확실히 구분되게(어두운 테마는 밝은 테두리)
                   + f";--text:{T['ink']};--radius:10px"
                   + (";--tipbg:#2b323d;--tipfg:#f1f4f8;--tipline:#6b7686;--backdrop:rgba(0,0,0,.6)" if T['dark']
                      else f";--tipbg:{'#000000' if key == 'contrast' else '#1c2230'};--tipfg:#ffffff;--tipline:{'#000000' if key == 'contrast' else '#1c2230'};--backdrop:rgba(28,34,48,.38)")
                   + "}")
    return report, "\n".join(css)


if __name__ == "__main__":
    report, css = build()
    bad = 0
    for key, name, rows in report:
        print(f"[{name}]", " ".join(f"{k}={v}" for k, v in rows.items()))
        for k, v in rows.items():
            need = 3.0 if k.startswith("밑줄") else 4.5
            if v < need:
                bad += 1
                print("   ! 기준 미달:", k, v)
    out = os.path.join(os.path.dirname(__file__), "..", "web", "themes.css")
    with open(out, "w", encoding="utf-8") as f:
        f.write("/* tools/themes.py가 만든 파일 — 직접 고치지 말 것 */\n" + css + "\n")
    print("기준 미달", bad, "건 · web/themes.css 저장")
    sys.exit(1 if bad else 0)
