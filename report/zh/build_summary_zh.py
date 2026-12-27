"""Build the Chinese guide PDF from docs/guide_zh.md (single source) via headless Chrome.

usage: python report/zh/build_summary_zh.py   (writes report/zh/summary_zh.html and p2g_summary_zh.pdf)
The method graph (SVG) is inserted at the <!--GRAPH--> marker of the markdown.
"""
import html, os, re, subprocess

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "../../docs/guide_zh.md")
E = html.escape


def box(x, y, w, h, title, lines, cls="b"):
    t = f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' class='{cls}'/>"
    t += f"<text x='{x + w / 2}' y='{y + 21}' class='bt'>{E(title)}</text>"
    for i, ln in enumerate(lines):
        t += f"<text x='{x + w / 2}' y='{y + 42 + i * 17}' class='bl'>{E(ln)}</text>"
    return t


def arrow(x1, y1, x2, y2, label=None):
    t = f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' class='ar' marker-end='url(#ah)'/>"
    if label:
        t += f"<text x='{(x1 + x2) / 2 + 6}' y='{(y1 + y2) / 2 + 4}' class='al'>{E(label)}</text>"
    return t


def graph():
    s = ["<svg viewBox='0 0 1060 660' xmlns='http://www.w3.org/2000/svg'>",
         "<defs><marker id='ah' markerWidth='10' markerHeight='8' refX='9' refY='4' orient='auto'>"
         "<path d='M0,0 L10,4 L0,8 z' fill='#555'/></marker></defs>"]
    s.append("<text x='10' y='22' class='lane'>訓練（離線做一次）</text>")
    bw, bh, y0 = 240, 160, 36
    xs = [10, 280, 550, 820]
    s.append(box(xs[0], y0, bw, bh, "資料", ["GAPS：真人寫的吉他譜", "POP909：鋼琴曲（只當 prompt）", "沒有鋼琴↔吉他配對資料", "橋樑 = content：", "旋律 ＋ 每拍和弦"], "d"))
    s.append(box(xs[1], y0, bw, bh, "Stage 1", ["self-supervised learning", "吉他譜的 content → 還原吉他譜", "資料增強：simplify、pianoize、", "melody thinning、前一小節 context", "條件 token：難度、手部限制"]))
    s.append(box(xs[2], y0, bw, bh, "Stage 2", ["RL（GRPO），規則 reward：", "旋律 F1 ＋ 和弦可辨識度", "＋ 難度符合 ＋ 織體像真人", "masked log-prob（穩定訓練）", "→ tmeldq5_llc（客觀指標最高）"]))
    s.append(box(xs[3], y0, bw, bh, "Stage 3", ["RL（GRPO），聽感 reward：", "旋律在最高音", "跟原曲節奏", "音不要太密（> 3.4 音／拍才罰）", "→ llc_lis3（聽感最好）"], "h"))
    for i in range(3):
        s.append(arrow(xs[i] + bw, y0 + bh / 2, xs[i + 1] - 4, y0 + bh / 2))
    s.append(box(400, 244, 260, 80, "模型", ["85M decoder-only Transformer", "輸出吉他譜 tokens（弦、格、時間）"], "mo"))
    s.append(arrow(xs[3] + bw / 2, y0 + bh, 664, 276, "訓練好的權重"))
    s.append("<text x='10' y='362' class='lane'>推論（使用者每次呼叫）</text>")
    y1, bh2, bw2 = 376, 170, 196
    xs2 = [10, 220, 430, 640, 850]
    s.append(box(xs2[0], y1, bw2, bh2, "1. 輸入", ["鋼琴 MIDI", "或 鋼琴錄音：", "Basic Pitch 轉成音符", "→ 偵測拍點", "→ 修正相位、去抖動"], "d"))
    s.append(box(xs2[1], y1, bw2, bh2, "2. 抽 content", ["learned melody extractor", "（哪些音是旋律）", "learned chord recogniser", "（每拍是什麼和弦）"]))
    s.append(box(xs2[2], y1, bw2, bh2, "3. 切段 ＋ 條件", ["每 4 小節一段", "附上前一小節的吉他譜", "使用者指定：", "難度 beg / int / adv", "或手部限制"]))
    s.append(box(xs2[3], y1, bw2, bh2, "4. 生成與挑選", ["grammar ＋ hand mask", "每段取樣 8 個候選", "跨段 beam search（2 條）", "挑選看 reward ＋", "接縫順不順"], "mo"))
    s.append(box(xs2[4], y1, bw2, bh2, "5. 輸出", ["獨奏吉他譜", "（每個音的弦 ＋ 格）", "→ MIDI／音檔"], "d"))
    for i in range(4):
        s.append(arrow(xs2[i] + bw2, y1 + bh2 / 2, xs2[i + 1] - 4, y1 + bh2 / 2))
    s.append(arrow(530, 324, xs2[3] + bw2 / 2, y1 - 2))
    ly = 580
    for i, (cls, txt) in enumerate([("d", "資料／輸入輸出"), ("b", "訓練或處理步驟"), ("h", "第一輪聽測後新增"), ("mo", "模型與解碼")]):
        s.append(f"<rect x='{10 + i * 230}' y='{ly}' width='22' height='16' rx='3' class='{cls}'/>"
                 f"<text x='{40 + i * 230}' y='{ly + 13}' class='lg'>{E(txt)}</text>")
    s.append(f"<text x='10' y='{ly + 50}' class='lg'>llc_lis3 = tmeldq5_llc 再多做 600 步 Stage 3；arrange.py 目前的預設仍是 tmeldq5_llc。</text>")
    s.append("</svg>")
    return "".join(s)


CSS = """
@page { size: A4; margin: 14mm 13mm; }
body { font-family: "PingFang TC", "Heiti TC", "Noto Sans CJK TC", sans-serif; font-size: 10.5pt; color: #222; line-height: 1.55; }
h1 { font-size: 18pt; margin: 0 0 4pt; } h1 + p { color: #666; font-size: 9.5pt; }
h2 { font-size: 14pt; border-bottom: 2px solid #335; padding-bottom: 2pt; margin-top: 16pt; }
h3 { font-size: 12pt; margin: 12pt 0 4pt; color: #1a4d8f; } h4 { font-size: 11pt; margin: 10pt 0 3pt; color: #335; }
p { margin: 4pt 0; } ul, ol { margin: 2pt 0 6pt; padding-left: 18pt; } li { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 4pt 0 10pt; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; vertical-align: top; } th { background: #eef1f7; }
tr { page-break-inside: avoid; }
code { font-family: Menlo, monospace; font-size: 8.8pt; background: #f3f3f3; padding: 0 2pt; }
pre { background: #f6f6f6; border-left: 3px solid #999; padding: 5pt 8pt; font-size: 8.8pt; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
hr { border: 0; border-top: 1px solid #ddd; margin: 10pt 0; }
svg { width: 100%; height: auto; } .b { fill: #eef3fb; stroke: #4a6fa5; stroke-width: 1.4; }
.d { fill: #f6f6f6; stroke: #888; stroke-width: 1.2; } .h { fill: #fff4e5; stroke: #d98c1f; stroke-width: 1.6; }
.mo { fill: #eaf6ea; stroke: #3d8b3d; stroke-width: 1.6; }
.bt { font-size: 14px; font-weight: 700; text-anchor: middle; fill: #223; } .bl { font-size: 12px; text-anchor: middle; fill: #333; }
.ar { stroke: #555; stroke-width: 1.6; } .al { font-size: 11px; fill: #555; } .lane { font-size: 14px; font-weight: 700; fill: #335; }
.lg { font-size: 12px; fill: #333; }
"""


LIST = re.compile(r"^( *)([-*]|\d+\.) ")


def prep(md):
    """GitHub-style markdown -> python-markdown: nested lists / list continuations indented by 4 instead of 2-3
    spaces, and a blank line before a list that directly follows a paragraph."""
    out, prev = [], ""
    for line in md.split("\n"):
        m = LIST.match(line)
        if m:
            ind = len(m.group(1))
            line = " " * (0 if ind == 0 else 4 if ind <= 3 else 8) + line[ind:]
            if prev.strip() and not LIST.match(prev):
                out.append("")
        elif re.match(r"^ {2,3}\S", line):
            line = "    " + line.lstrip(" ")
        out.append(line)
        prev = line
    return "\n".join(out)


def nowrap_short_cells(h):
    """Keep short table cells such as '0–1' or '≥ 0' on one line."""
    return re.sub(r"<td>([^<]{1,6})</td>", r"<td style='white-space:nowrap'>\1</td>", h)


def build():
    md = prep(open(SRC, encoding="utf-8").read())
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
    body = nowrap_short_cells(body)
    body = body.replace("<p><!--GRAPH--></p>", graph()).replace("<!--GRAPH-->", graph())
    page = (f"<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'><title>P2G 說明</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    out = os.path.join(HERE, "summary_zh.html")
    open(out, "w", encoding="utf-8").write(page)
    pdf = os.path.join(HERE, "p2g_summary_zh.pdf")
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    "file://" + out], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    print(out, pdf)


if __name__ == "__main__":
    build()
