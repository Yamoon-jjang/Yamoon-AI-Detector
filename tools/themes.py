"""테마 색 정의 + 글자 대비 검사(웹 접근성 기준 WCAG). 실행하면 web/themes.css를 만든다.
기준에 못 미치는 글자색은 기준을 넘을 때까지 자동으로 진하게(밝은 테마)·밝게(어두운 테마) 고친다."""
import os, sys

THEMES = {
  "light": dict(name="맑은 흰색", dark=False, bg="#f4f6f9", card="#ffffff", soft="#f7f8fb", soft2="#e9ecf1",
      line="#e1e5eb", line2="#cfd5de", ink="#141a24", sub="#454f60", mute="#5f6878",
      pri="#2b4a8b", pri2="#e6ecf8", sel="#e8eefa", seal="#c23b2e",
      ai="#c0302a", ai2="#fbeceb", mid="#a65f05", mid2="#fdf2e1", hu="#16774c", hu2="#e3f3ea"),
  "paper": dict(name="종이", dark=False, bg="#f5f4ef", card="#fffefb", soft="#faf8f3", soft2="#ece9e1",
      line="#e4e0d6", line2="#d3cec1", ink="#1c2230", sub="#4d5464", mute="#636a77",
      pri="#27407a", pri2="#e8edf7", sel="#ecefF6", seal="#c23b2e",
      ai="#bf322b", ai2="#fbecea", mid="#9f5d06", mid2="#fdf3e1", hu="#16754b", hu2="#e5f4ec"),
  "slate": dict(name="푸른 회색", dark=False, bg="#e9eef3", card="#fbfcfd", soft="#f2f5f8", soft2="#dde4ec",
      line="#d5dde6", line2="#c1ccd8", ink="#122033", sub="#3f4d60", mute="#58667a",
      pri="#1b5884", pri2="#e0edf6", sel="#e2eef8", seal="#c23b2e",
      ai="#bd2f2a", ai2="#f9e9e9", mid="#9c5a05", mid2="#fbf0de", hu="#14704a", hu2="#e0f1e8"),
  "dark": dict(name="어두운 테마", dark=True, bg="#13161b", card="#1c2027", soft="#22272f", soft2="#2c323b",
      line="#2f3640", line2="#3f4752", ink="#e9ecf1", sub="#bcc4cf", mute="#9aa3b0",
      pri="#8fb0f0", pri2="#253149", sel="#24304a", seal="#d0493d",
      ai="#ff8b80", ai2="#3a2324", mid="#f2b35a", mid2="#3b301c", hu="#5fd39a", hu2="#1b3429"),
  "contrast": dict(name="고대비", dark=False, bg="#ffffff", card="#ffffff", soft="#f3f3f3", soft2="#d9d9d9",
      line="#7a7a7a", line2="#4d4d4d", ink="#000000", sub="#111111", mute="#2e2e2e",
      pri="#0a3a8c", pri2="#dce6fa", sel="#dde7fb", seal="#b0261b",
      ai="#a40000", ai2="#fde3e3", mid="#7a4100", mid2="#fdecd5", hu="#005c28", hu2="#dcf2e4"),
}
# 판정·버튼처럼 흰 글자를 얹는 '진한 바탕색' (어두운 테마에서도 흰 글자가 읽히게 따로 둔다)
SOLID = {"pri": "#2b4a8b", "ai": "#b3261e", "mid": "#975200", "hu": "#13734a"}
SOLID_THEME = {"slate": {"pri": "#1b5884"}, "paper": {"pri": "#27407a"}, "contrast": {"pri": "#0a3a8c", "ai": "#a40000", "mid": "#6e3b00", "hu": "#005c28"},
               "dark": {"pri": "#3a5fae"}}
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
                   + f";--shadow:{'0 1px 2px rgba(0,0,0,.4),0 6px 20px rgba(0,0,0,.35)' if T['dark'] else '0 1px 2px rgba(20,30,50,.05),0 6px 20px rgba(20,30,50,.06)'}"
                   + f";--hl-ai:{'rgba(255,110,100,.16)' if T['dark'] else 'rgba(226,75,74,.18)'};--hl-ai2:{'rgba(255,150,120,.12)' if T['dark'] else 'rgba(240,153,123,.2)'}"
                   + f";--hl-mid:{'rgba(242,179,90,.14)' if T['dark'] else 'rgba(250,199,117,.25)'};color-scheme:{'dark' if T['dark'] else 'light'}"
                   # 공용 이름(본문 글자색 별칭)·모서리, 말풍선은 테마 바탕과 확실히 구분되게(어두운 테마는 밝은 테두리)
                   + f";--text:{T['ink']};--radius:14px"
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
