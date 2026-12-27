"""5-minute English talk: slides PDF + transcript PDF (headless Chrome).

usage: python3 report/talk/slides/build_slides.py
writes report/talk/slides/p2g_talk_slides.pdf and p2g_talk_transcript.pdf (+ the HTML sources)
Numbers: report/report.md, docs/experiment_notes.md, docs/guide_zh.md.
"""
import html
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
E = html.escape
DEMO = "https://scf1030.asuscomm.com:18082/demo/"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


# ------------------------------------------------------------------ building blocks
def box(title, sub="", cls="", w=None):
    st = f" style='width:{w}px'" if w else ""
    s = f"<div class='sub'>{sub}</div>" if sub else ""
    return f"<div class='box {cls}'{st}><div class='bt'>{title}</div>{s}</div>"


def down(label=""):
    lab = f"<span>{label}</span>" if label else ""
    return f"<div class='down'><i></i>{lab}</div>"


def flow(*items):
    """Top-down flow: items are box() strings; arrows go between them."""
    out = []
    for i, x in enumerate(items):
        if i:
            out.append(down())
        out.append(x)
    return "<div class='flow'>" + "".join(out) + "</div>"


def cols(*columns, gap=60):
    return f"<div class='cols' style='gap:{gap}px'>" + "".join(f"<div class='col'>{c}</div>" for c in columns) + "</div>"


SLIDES = []  # (section, title, body_html, takeaway, spoken Chinese)


def slide(section, title, body, take, zh):
    SLIDES.append((section, title, body, take, zh))


# ------------------------------------------------------------------ slides
# Every number on a slide is either a measurement or a choice with its source written next to it
# (ablation in docs/experiment_notes.md, a GAPS percentile in configs/physics.json, a round-1 listening correlation),
# or it is marked "not tuned".
def term(expr, why, ev="", cls=""):
    """A formula term with its motivation (and evidence) written right under it."""
    e = f"<div class='te'>{ev}</div>" if ev else ""
    return f"<div class='term {cls}'><div class='tx'>{expr}</div><div class='tl'></div><div class='tn'>{why}</div>{e}</div>"


def eq(*parts):
    return "<div class='eq'>" + "".join(x if x.startswith("<div") else f"<div class='op'>{x}</div>" for x in parts) + "</div>"


def foot(text):
    return f"<div class='foot'>{text}</div>"


slide("", "", f"""
  <div class='titlepage'>
    <div class='rule'></div>
    <h1>Piano &rarr; Guitar</h1>
    <h2>Arranging piano for solo guitar, without paired data</h2>
    <p class='who'>Presenters: 賀少緯, 吳以路, 林凱風, 何吉峻</p><p class='who'>Final Project &nbsp;·&nbsp; Dec 2026</p>
    <div class='rule'></div>
  </div>""", "",
      "大家好，今天介紹怎麼把一首鋼琴曲，自動變成一個人、一把吉他就彈得出來的吉他譜。")

slide("", "Outline", f"""
  <div class='outline'>
    {box("Methodology", "workflow · data · training · reward", "c-m", 760)}
    {box("Results", "our metrics · scores", "c-r", 760)}
    {box("Findings", "three lessons · limitations · demo", "c-f", 760)}
  </div>""", "",
      "我會依序講 methodology、results，最後是 findings 和 demo。")

# --- Methodology
slide("Methodology", "System workflow", flow(
    box("Piano", "MIDI or audio", "c-io"),
    box("Content extractor", "melody + chord per beat", "c-b"),
    box("Arranger &nbsp;<small>85M Transformer</small>", "+ difficulty or hand limits", "c-ours"),
    box("Constrained decoding", "only playable fingerings", "c-b"),
    box("Guitar tab + audio", "string and fret per note", "c-io")),
    "Piano in, playable guitar tab out.",
    "推論時先從鋼琴抽出旋律和每拍的和弦，再由 Transformer 依使用者的難度條件寫出吉他譜，解碼時只允許彈得出來的指法。")

slide("Methodology", "Data pipeline", cols(
    flow(box("GAPS", "real guitar tabs", "c-io", 420),
         box("Content of each tab", "melody + chords", "c-b", 420),
         box("Stage 1 pairs", "content &rarr; original tab", "c-ours", 420)),
    flow(box("POP909", "pop songs, piano MIDI", "c-io", 420),
         box("4-bar segments", "+ human labels", "c-b", 420),
         box("RL prompts + eval", "Stage 2 and 3", "c-ours", 420))),
    "No paired piano–guitar data is needed.",
    "我們沒有鋼琴和吉他的配對資料，所以用 GAPS 的真實吉他譜教模型怎麼寫，POP909 的鋼琴曲只拿來當強化學習的題目和評估。")

slide("Methodology", "Training workflow", flow(
    box("Stage 1 · Self-supervised reconstruction", "GAPS tabs", "c-b", 680),
    box("Stage 2 · GRPO, rule reward", "POP909 piano prompts", "c-ours", 680),
    box("tmeldq5_llc", "best on objective metrics", "c-ck", 460),
    box("Stage 3 · GRPO, listener reward", "best dev checkpoint: step 200 of 600", "c-ours", 680),
    box("llc_lis3", "best in the listening test", "c-ck", 460)),
    "One training line, two checkpoints.",
    "訓練是一條線三個階段：Stage 2 得到客觀指標最好的模型，再做 Stage 3，取 dev 分數最好的第 200 步，得到聽起來最好的模型。")

slide("Methodology", "Key algorithm ① · Stage 1 reconstruction", flow(
    box("Real guitar tab", "", "c-io", 600),
    box("simplify", "randomly thin it &rarr; easier target", "c-b", 600),
    box("Strip to content + pianoize", "make the input look like piano", "c-b", 600),
    box("+ hindsight condition", "difficulty measured on the target", "c-b", 600),
    box("Transformer rebuilds the tab", "", "c-ours", 600)),
    "Rebuild a tab from its skeleton.",
    "Stage 1 把真實吉他譜剝到只剩旋律和和弦，讓模型還原；simplify 和 pianoize 這兩個資料增強，讓難度控制和鋼琴輸入能用。")

slide("Methodology", "Key algorithm ② · GRPO loop", flow(
    box("Piano segment", "prompt", "c-io", 600),
    box("Sample G = 8 tabs", "G 4: CA .58 · G 8: .60 · G 16: no gain", "c-b", 600),
    box("Score each tab", "reward", "c-b", 600),
    box("Advantage", "z-score within the 8", "c-b", 600),
    box("Update", "masked log-prob · KL anchor", "c-ours", 600)),
    "Sample, score, move toward the better samples.",
    "Stage 2 和 3 用 GRPO：每段鋼琴寫 8 份譜、各自打分，模型往比組內平均好的方向更新；8 份是在同樣算力下和 4、16 份比過的。")

slide("Methodology", "Reward · Stage 2 (rules)", eq(
    "R =",
    term("½(R<sub>mel</sub> + R<sub>chord</sub>)", "keep melody + chords", "drop one: MA .89&rarr;.71, CA .49&rarr;.30", "t-o"),
    "+", term("0.5·R<sub>style</sub>", "look like real tabs", "0.5 best of .25 / .5 / 1", "t-b"),
    "+", term("0.6·R<sub>diff</sub>", "if a level is asked", "drop it: adv CSR .67&rarr;.39", "t-b")) +
    foot("Removed R<sub>play</sub> (hand effort): it paid for fewer notes. CA .49 &rarr; .54 without it.<br>"
         "Not tuned: the equal ½ / ½ split and the 0.6 (from our research plan)."),
    "Every term stays because removing it hurt.",
    "Stage 2 的 reward：旋律和和弦各佔一半，再加 style 和難度項；每一項都做過拿掉的實驗，拿掉就變差，只有 playability 項拿掉反而變好。")

slide("Methodology", "R<sub>mel</sub> · strict melody F1", eq(
    "R<sub>mel</sub> = F1(",
    term("P", "no filler notes", "loose P: 4.6 notes/beat, MA .65", "t-o"), ",",
    term("R", "no melody note lost", "", "t-o"), ")  on",
    term("(onset, pitch class)", "octave may change on guitar", "", "t-b")) +
    foot("Best of all 12 keys: the guitar may play in another key."),
    "Precision blocks reward hacking.",
    "旋律用 F1：recall 確保旋律音沒漏；precision 一定要嚴格，放寬時模型會在旋律之間塞填充音來騙分。")

slide("Methodology", "R<sub>chord</sub> · chord recognisability", eq(
    "R<sub>chord</sub> =",
    term("mean<sub>beats</sub>", "chord heard in our output", "old note-coverage reward: .79, CA only .41", "t-b"), "[",
    term("0.6·𝟙[root]", "root sets most of the sound", "", "t-o"), "+",
    term("0.4·𝟙[root ∧ quality]", "major / minor for full marks", "", "t-o"), "]") +
    foot("Not tuned: the 0.6 / 0.4 split."),
    "Reward the chord you hear, not the notes you cover.",
    "和弦看輸出聽起來是什麼和弦：根音對給 0.6，大調小調也對才拿滿分；舊的「音有沒有蓋到」reward 很高，但和弦準確率很低。")

slide("Methodology", "R<sub>diff</sub> · difficulty target", eq(
    "R<sub>diff</sub> = exp(−|",
    term("q(D)", "D as a percentile of real tabs", "", "t-b"), "−",
    term("q*", "random target inside the level", "int CSR .82 &rarr; .88 vs flat band", "t-o"), "| /",
    term("0.1", "width", "not tuned", "t-b"), ")") +
    foot("q* ranges · beg .05–.30 · int .38–.62 · adv .72–.97<br>= the three thirds of real tabs, minus a small margin (margin not tuned)."),
    "A moving target fills the whole level.",
    "難度先換成真實吉他譜的百分位，每次在指定等級的三分之一區間裡隨機抽目標；比起只看有沒有落在區間，中級的成功率從 .82 升到 .88。")

slide("Methodology", "R<sub>style</sub> · batch style matching", eq(
    "R<sub>style</sub> =",
    term("mean<sub>7 features</sub>", "texture: fret, chord size, density…", "", "t-b"), "min(1,",
    term("p<sub>real</sub>(bin)", "real tabs, same level", "", "t-b"), "/",
    term("p<sub>batch</sub>(bin)", "crowded choices earn less", "drop it: diversity .62&rarr;.49", "t-o"), ")"),
    "No collapse onto one way of playing.",
    "style 項比較這一批輸出和真實吉他譜的織體分布，大家擠在同一種彈法時分數會變低；拿掉它，多樣性從 .62 掉到 .49。")

slide("Methodology", "Reward · Stage 3 (listener)", eq(
    "R′ =",
    term("R<sub>chord ×1.5</sub>", "protect chords", "next slide", "t-b"),
    "+", term("1·top", "melody on top", "round 1: r = +.36 with overall", "t-o"),
    "+", term("1·sync", "keep piano rhythm", "rules 100% vs ours 89% on piano onsets", "t-o"),
    "−", term("0.5·max(0, npq − 3.4)", "fewer notes", "round 1: r = −.38 with overall", "t-o")) +
    foot("sync weight 2 removed chord tones, so 1. Not tuned: weight 1 on top."),
    "Every new term is a round-1 listener finding.",
    "Stage 3 加的三項都來自第一輪聽測的相關分析：旋律在最上面分數越高、規則系統完全跟鋼琴節奏、音越多分數越低。")

slide("Methodology", "Density penalty · where 3.4 comes from", eq(
    "−0.5·max(0,",
    term("npq", "notes per beat", "", "t-b"), "−",
    term("3.4", "rule baseline's density", "3.36 on 8 tuning songs", "t-o"), ")") + """
  <table class='res sm'>
    <tr><th>density penalty</th><th>notes / clip</th><th>chord acc.</th></tr>
    <tr><td>linear, weight 0.3</td><td>76</td><td>.56–.60</td></tr>
    <tr><td>above 3.0, weight 0.5</td><td>87</td><td>.81</td></tr>
    <tr class='o'><td>above 3.4 + chord ×1.5</td><td>91</td><td>.88</td></tr>
  </table>""",
    "Penalise only the excess, or the chords disappear.",
    "3.4 是規則系統每拍的音數，也就是聽眾比較喜歡的密度；我們試了三版，只罰超過 3.4 的部分、再加重和弦，和弦準確率才保住。")

# --- Results: our metrics, one per slide
def metric(name, full, pipeline, formula, rng, zh):
    slide("Results · Metrics", f"{name} · {full}", f"""
      <div class='metric'>
        {flow(*pipeline)}
        <div class='mdef'><div class='formula sm'>{formula}</div><div class='range'>{rng}</div></div>
      </div>""", "", zh)


metric("MA", "melody accuracy",
       [box("Input melody", "", "c-io", 460), box("Melody heard in output", "extractor on the tab", "c-b", 460),
        box("Match notes", "onset + pitch class", "c-b", 460)],
       "MA = F1 of matched melody notes", "0 – 1 · higher is better",
       "MA 是輸入旋律和輸出裡聽到的旋律之間的 F1，越高越好。")
metric("CA", "chord accuracy",
       [box("Source chord per beat", "", "c-io", 460), box("Chord heard in output", "extractor on the tab", "c-b", 460),
        box("Same root and quality?", "", "c-b", 460)],
       "CA = matching beats / all beats", "0 – 1 · higher is better",
       "CA 是每一拍輸出聽起來還是原本和弦的比例，越高越好。")

slide("Results · Metrics", "D · playing difficulty", eq(
    "D =",
    term("span / s<sub>max</sub>", "hand stretch", "s<sub>max</sub> 112.8 mm = p99.5 of real tabs", "t-b"),
    "+", term("0.5·min(v / v<sub>free</sub>, 3)", "hand speed", "v<sub>free</sub> 637 mm/s = p95 of real tabs", "t-b"),
    "+", term("fret / 12", "how high", "fret 12 = one octave up", "t-b"),
    "+", term("barre rate", "full-finger chords", "", "t-b")) +
    foot("≥ 0 · lower is easier · not tuned: the 0.5 and the cap 3<br>Check: 3 difficulty scores from other papers also rank beg &lt; int &lt; adv (84–100%)"),
    "",
    "D 衡量左手的負擔：張多開、移多快、按多高、多常封閉和弦；每項都用真實吉他譜的分位數歸一化，越低越簡單。")

metric("CSR", "condition success rate",
       [box("Requested level", "beg · int · adv", "c-io", 460),
        box("Level band of D", "thirds of real tabs: .54 / .83", "c-b", 460), box("Output inside the band?", "", "c-b", 460)],
       "CSR = outputs in band / all outputs", "0 – 1 · higher is better",
       "CSR 是輸出落在使用者指定難度區間的比例，區間用真實吉他譜難度的三等分來切。")
metric("top", "melody on top",
       [box("Each melody note", "", "c-io", 460), box("Highest note at that time", "", "c-b", 460),
        box("Same pitch class?", "", "c-b", 460)],
       "top = melody notes on top / all", "0 – 1 · higher is better",
       "top 檢查每個旋律音是不是當下最高的音，因為旋律在最上面才聽得清楚。")

# --- Results: scores
slide("Results", "Objective results", """
  <table class='res'>
    <tr><th></th><th>MA</th><th>CA</th><th>CSR beg / int / adv</th></tr>
    <tr class='o'><td>Ours (Stage 2)</td><td>.978</td><td>.92</td><td>.96 / .90 / .96</td></tr>
    <tr><td>Rule baseline</td><td>.936</td><td>.82</td><td>.08 / .19 / .73</td></tr>
    <tr><td>Stage 1 only</td><td>.775</td><td>.28</td><td>.52 / .40 / .63</td></tr>
  </table>""",
    "Better melody and chords; rules cannot follow difficulty.",
    "我們的模型旋律和和弦都比規則系統好，而且能照指定難度彈，這是規則系統做不到的。")


def bars(rows):
    return "".join(f"<div class='hb'><span class='hn'>{n}</span><span class='hbar {c}' style='width:{(v - 1) / 4 * 300:.0f}px'></span>"
                   f"<span class='hv'>{v:.2f}</span></div>" for n, v, c in rows)


slide("Results", "Listening test · overall (1–5)", cols(
    "<div class='round'>Round 1 · 7 raters</div>" + bars([("Rules", 3.86, "g"), ("Stage 2", 3.06, "b")]),
    "<div class='round'>Round 2 · 3 raters</div>" + bars([("Rules", 3.73, "g"), ("Stage 3", 3.07, "o"),
                                                          ("Stage 2", 2.67, "b")]), gap=60),
    "The listener reward closed about 40% of the gap.",
    "第一輪聽眾偏好規則系統；加了 listener reward 之後，和它的差距從 1.07 縮到 0.67，大約四成。")

# --- Findings
slide("Findings", "① Objective metrics ≠ listening", cols(
    box("Chord accuracy", "Ours .90 &nbsp;&gt;&nbsp; Rules .82", "c-b big", 480),
    box("Listener score", "Ours 3.06 &nbsp;&lt;&nbsp; Rules 3.86", "c-bad big", 480), gap=40) +
    "<div class='why'>Cause: melody buried under too many notes.</div>",
    "Measure what listeners hear.",
    "第一個發現：我們的和弦準確率贏規則系統，聽眾卻比較喜歡規則系統，因為旋律被太多音蓋住了。")

slide("Findings", "② RL collapse = train–sample mismatch", flow(
    box("Sampling", "illegal tokens masked out", "c-b", 660),
    box("Training (before)", "log-prob over all tokens", "c-bad", 660),
    box("Probability leaks to unsampled tokens", "collapse at 1.7k–4.7k steps", "c-bad", 660),
    box("Fix: masked log-prob", "still improving at 12k steps", "c-ours", 660)),
    "Train on the distribution you sample from.",
    "第二個發現：長時間 RL 一直崩，原因是取樣和訓練用的機率分布不同，改成用同一個 mask 算 log-prob 就穩定了。")

slide("Findings", "③ Bottleneck: finding the melody", """
  <table class='res'>
    <tr><th>Melody given to the arranger</th><th>MA vs human labels</th></tr>
    <tr><td>Human-labelled</td><td>.92</td></tr>
    <tr class='o'><td>Extracted from MIDI</td><td>.77</td></tr>
    <tr><td>Extracted from audio</td><td>.57</td></tr>
  </table>""",
    "Better melody extraction is the next step.",
    "第三個發現：給模型人工標註的旋律可以到 .92，所以剩下的損失主要在找出旋律，不在編曲。")

slide("Findings", "Limitations", """
  <div class='defs lim'>
    <div><b>Small test</b> 3 raters in round 2</div>
    <div><b>Trade-off</b> chord acc. .92 &rarr; .88</div>
    <div><b>Audio input</b> melody acc. only .57</div>
    <div><b>Not played</b> no guitarist has checked it</div>
  </div>""",
    "Promising, but not yet proven.",
    "限制有四點：聽測人數少、聽感 reward 讓和弦準確率小降、錄音輸入較弱，以及彈不彈得出來還沒請真人驗證。")

slide("Demo", "Demo", f"""
  <div class='demo'>
    <div class='url'><a href='{DEMO}'>{DEMO}</a></div>
    <div class='dl'>6 choruses · piano vs Stage 3 vs Stage 2</div>
    <div class='dl'>Same song, different hands</div>
  </div>""",
    "Thank you!",
    "最後是 demo，我播一段副歌，再播一段手部限制的版本，大家可以注意旋律是不是在最上面；謝謝大家。")

PLAY_SEC = {"Demo": 15}  # extra seconds to play two clips


def speech_sec(r):
    return max(5, round(len(r[4]) / 4.5)) + PLAY_SEC.get(r[1], 0)  # ~4.5 Chinese characters per second


CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "Avenir Next", "Helvetica Neue", "PingFang TC", sans-serif; color: #1f2633; }
.page { width: 1280px; height: 720px; position: relative; page-break-after: always; overflow: hidden; background: #fff; }
.page h3 { position: absolute; left: 56px; top: 30px; margin: 0; font-size: 44px; color: #d35400; font-weight: 700; }
.sec { position: absolute; right: 56px; top: 40px; font-size: 22px; color: #fff; background: #0f7a5a; padding: 4px 14px; border-radius: 999px; }
.body { position: absolute; left: 56px; right: 56px; top: 104px; bottom: 96px; display: flex; align-items: center; justify-content: center; }
.take { position: absolute; left: 0; right: 0; bottom: 36px; text-align: center; font-size: 30px; font-weight: 700; color: #0f7a5a; }
.num { position: absolute; right: 30px; bottom: 14px; font-size: 20px; color: #999; }
.flow { display: flex; flex-direction: column; align-items: center; }
.box { border-radius: 14px; border: 2px solid #9aa7bd; background: #eef2f9; padding: 6px 26px; text-align: center; min-width: 300px; }
.bt { font-size: 30px; font-weight: 700; } .bt small { font-size: 24px; font-weight: 500; color: #555; }
.sub { font-size: 24px; color: #4b5567; margin-top: 1px; }
.big .sub { font-size: 30px; color: #1f2633; font-weight: 600; margin-top: 6px; } .big { padding: 18px 26px; }
.c-io { background: #f3eefa; border-color: #b9a2dc; } .c-b { background: #e8f1fb; border-color: #8fb3df; }
.c-ours { background: #fff1e3; border-color: #e08a3c; } .c-ck { background: #e6f6ee; border-color: #49a87a; }
.c-bad { background: #fdeceb; border-color: #e07b72; }
.c-m { background: #fff1e3; border-color: #e08a3c; } .c-r { background: #e8f1fb; border-color: #8fb3df; } .c-f { background: #e6f6ee; border-color: #49a87a; }
.down { height: 20px; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.down i { display: block; width: 0; height: 0; border-left: 10px solid transparent; border-right: 10px solid transparent; border-top: 13px solid #8a93a5; }
.cols { display: flex; justify-content: center; align-items: center; }
.outline { display: flex; flex-direction: column; gap: 26px; align-items: center; }
.outline .bt { font-size: 36px; } .outline .sub { font-size: 26px; }
.formula { font-size: 40px; font-weight: 700; text-align: center; margin-bottom: 30px; color: #1f2633; }
.formula.sm { font-size: 30px; margin: 0 0 10px; }
.defs { display: flex; flex-direction: column; gap: 14px; font-size: 27px; }
.defs b { display: inline-block; min-width: 210px; color: #d35400; }
.lim { font-size: 32px; } .lim b { min-width: 170px; }
.body:has(.formula) { flex-direction: column; }

.metric { display: flex; align-items: center; gap: 50px; }
.mdef { width: 470px; } .range { font-size: 28px; color: #0f7a5a; font-weight: 700; text-align: center; }
table.res { border-collapse: collapse; font-size: 30px; }
.res th, .res td { padding: 12px 28px; border-bottom: 2px solid #e3e6ee; text-align: center; }
.res th { font-size: 26px; color: #555; } .res td:first-child { text-align: left; } .res tr.o td { color: #d35400; font-weight: 700; }
.round { font-size: 28px; font-weight: 700; margin-bottom: 14px; }
.hb { display: flex; align-items: center; gap: 12px; margin: 12px 0; }
.hn { width: 130px; font-size: 26px; text-align: right; } .hv { font-size: 28px; font-weight: 700; }
.hbar { height: 30px; border-radius: 6px; display: inline-block; } .hbar.g { background: #9aa3b5; } .hbar.b { background: #6f9ee0; } .hbar.o { background: #e08a3c; }
.col { display: flex; flex-direction: column; }
.demo { text-align: center; } .url { font-size: 38px; font-weight: 700; margin-bottom: 30px; }
.url a, h2 a { color: #2f6fd6; text-decoration: none; }
.dl { font-size: 32px; margin: 10px 0; color: #333; }
.why { font-size: 28px; color: #b03a2e; margin-top: 30px; text-align: center; }
.body:has(.why) { flex-direction: column; }
.titlepage { text-align: center; width: 1000px; } .rule { height: 2px; background: #0f7a5a; margin: 30px 0; }
.titlepage h1 { font-size: 72px; color: #d35400; margin: 0; } .titlepage h2 { font-size: 32px; color: #d35400; margin: 10px 0 30px; }
.who { font-size: 28px; color: #555; margin: 6px 0; }
.eq { display: flex; align-items: flex-start; justify-content: center; gap: 6px; }
.op { font-size: 34px; font-weight: 700; padding-top: 4px; white-space: nowrap; }
.term { display: flex; flex-direction: column; align-items: center; flex: none; text-align: center; }
.tx { font-size: 34px; font-weight: 700; padding: 2px 10px; border-radius: 10px; white-space: nowrap; }
.tl { width: 3px; height: 24px; background: currentColor; opacity: .5; }
.tn, .te { max-width: 220px; } .tn { font-size: 26px; font-weight: 700; line-height: 1.2; }
.te { font-size: 24px; color: #444; line-height: 1.2; margin-top: 6px; }
.t-o .tx { background: #fff1e3; color: #c0540a; } .t-o .tl, .t-o .tn { color: #c0540a; }
.t-b .tx { background: #e8f1fb; color: #24589e; } .t-b .tl, .t-b .tn { color: #24589e; }
.body:has(.eq) { flex-direction: column; gap: 36px; }
.foot { font-size: 26px; color: #333; text-align: center; line-height: 1.4; }
table.res.sm { font-size: 28px; } .res.sm td, .res.sm th { padding: 8px 24px; }
"""


def build_slides():
    pages = []
    for i, (sec, title, body, take, *_rest) in enumerate(SLIDES, 1):
        top = f"<h3>{title}</h3>" if title else ""
        chip = f"<div class='sec'>{E(sec)}</div>" if sec else ""
        tk = f"<div class='take'>{E(take)}</div>" if take else ""
        body_box = f"<div class='body'>{body}</div>" if title else f"<div class='body' style='top:0;bottom:0'>{body}</div>"
        pages.append(f"<section class='page'>{top}{chip}{body_box}{tk}<div class='num'>{i}</div></section>")
    return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(pages)}</body></html>"


TCSS = """
@page { size: A4; margin: 16mm 16mm; }
body { font-family: "Avenir Next", "Helvetica Neue", "PingFang TC", sans-serif; color: #222; font-size: 12pt; line-height: 1.55; }
h1 { color: #d35400; font-size: 22pt; margin: 0 0 4pt; } .meta { color: #777; font-size: 10pt; margin-bottom: 10pt; }
.note { background: #e9f6f0; color: #0f6a4e; border-radius: 6pt; padding: 7pt 10pt; font-size: 10pt; margin-bottom: 10pt; }
.s { border-top: 1px solid #ddd; padding: 7pt 0 6pt; page-break-inside: avoid; }
.s h4 { margin: 0 0 3pt; font-size: 12.5pt; } .s h4 span { color: #999; font-weight: 400; font-size: 10pt; }
.en { font-size: 13pt; } .zh { color: #777; font-size: 10pt; margin-top: 2pt; }
"""


def build_transcript():
    secs = [speech_sec(r) for r in SLIDES]
    total = sum(secs)
    rows = []
    for i, (r, n) in enumerate(zip(SLIDES, secs), 1):
        name = r[1] or "Title"
        extra = "（含播放兩段音檔）" if r[1] in PLAY_SEC else ""
        rows.append(f"<div class='s'><h4>Slide {i} — {name} <span>（約 {n} 秒{extra}）</span></h4>"
                    f"<div class='en'>{E(r[4])}</div></div>")
    return (f"<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'><style>{TCSS}</style></head><body>"
            f"<h1>Piano → Guitar 演講逐字稿</h1>"
            f"<div class='meta'>中文演講、英文投影片 · 全長約 {total // 60} 分 {total % 60} 秒 · {len(SLIDES)} 張投影片 · 2026/12</div>"
            f"<div class='note'>原則：每頁一句話，講完就換頁。標題是投影片上的英文標題；秒數以每秒約 4.5 個字估算。</div>"
            f"{''.join(rows)}</body></html>")


def pdf(html_text, name):
    src = os.path.join(HERE, name + ".html")
    open(src, "w", encoding="utf-8").write(html_text)
    out = os.path.join(HERE, name + ".pdf")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                    "file://" + src], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    print(out)


if __name__ == "__main__":
    pdf(build_slides(), "p2g_talk_slides")
    pdf(build_transcript(), "p2g_talk_transcript")
