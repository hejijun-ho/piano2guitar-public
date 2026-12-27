"""Talk demo page (12-20): one self-contained index.html + audio/ from build_talk_clips.py's output.

usage: python report/talk/build_talk_page.py --clips talk_demo   (writes report/talk/site/index.html, copies audio)
"""
import argparse
import html
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
E = html.escape
ap = argparse.ArgumentParser()
ap.add_argument("--clips", default=os.path.join(HERE, "talk_demo"))
ap.add_argument("--out", default=os.path.join(HERE, "site"))
args = ap.parse_args()

NAMES = {330: ("小幸運", "田馥甄 · 2015"), 210: ("勇氣", "梁靜茹 · 2000"), 220: ("十年", "陳奕迅 · 2003"),
         520: ("曹操", "林俊傑 · 2006"), 640: ("甜蜜蜜", "鄧麗君 · 1979"), 170: ("光年之外", "鄧紫棋 · 2016")}  # release year
meta = json.load(open(os.path.join(args.clips, "clips.json"), encoding="utf-8"))
os.makedirs(os.path.join(args.out, "audio"), exist_ok=True)
for f in os.listdir(os.path.join(args.clips, "audio")):
    shutil.copy(os.path.join(args.clips, "audio", f), os.path.join(args.out, "audio", f))

VERSIONS = [
    {"key": "piano", "tag": "鋼琴原曲", "name": "鋼琴原曲", "cls": "v-piano",
     "model": "POP909 資料集的鋼琴 MIDI", "line": "參考答案：模型拿到的就是這段鋼琴。"},
    {"key": "lis3", "tag": "A · 人評最高", "name": "聽感最佳", "cls": "v-a",
     "model": "llc_lis3", "line": "Stage 1 ＋ Stage 2 ＋ Stage 3（聽感 reward）"},
    {"key": "llc", "tag": "B · 客觀指標最高", "name": "客觀指標最佳", "cls": "v-b",
     "model": "tmeldq5_llc", "line": "Stage 1 ＋ Stage 2（規則 reward），目前 arrange.py 的預設"},
]


def mean(k, f):
    v = [s["systems"][k][f] for s in meta["songs"]]
    return sum(v) / len(v)


def song_card(s):
    title, artist = NAMES[s["sid"]]
    rows = "".join(f"""
      <div class="track {v['cls']}"><button class="play" data-src="audio/{s['sid']:03d}_{v['key']}.mp3" aria-label="播放 {E(v['tag'])}"><span class="ic"></span></button>
        <div class="tinfo"><div class="tname">{E(v['tag'])}</div><div class="bar"><div class="fill"></div></div></div></div>""" for v in VERSIONS)
    return f"""
  <article class="song"><header><h3>{E(title)}</h3><span class="artist">{E(artist)}</span></header>{rows}
  </article>"""


A_n, B_n = mean("lis3", "notes"), mean("llc", "notes")
A_t, B_t = mean("lis3", "top_f1"), mean("llc", "top_f1")


cond = json.load(open(os.path.join(args.clips, "clips_cond.json"), encoding="utf-8"))
CV = {e["sid"]: e["variants"] for e in cond["songs"]}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# (block title, star, songs, left variant, right variant, labels, expected hearing, what changes for the player)
BLOCKS = [
    ("手部限制：給手小的初學者", True, [210, 330], "none", "strict", ("不指定", "嚴格限制"),
     "限制版整體比較低、比較悶；音的數量差不多。",
     "限制內容：手張開 ≤ 6 公分、不用封閉和弦、最高按到第 5 格。"),
    ("只限制「最高按到第 5 格」", False, [170], "none", "fret5", ("不指定", "最高第 5 格"),
     "和上一組很像：高音不見了，整體變低。",
     "只改一個旋鈕，效果主要來自不准用高把位。"),
    ("難度：初級 vs 高級", False, [220], "beg", "adv", ("初級", "高級"),
     "高級版旋律比較高、比較亮；音的數量幾乎一樣，難度差在手上。",
     "難度看的是手：張多開、移多快、按多高。"),
]


def fretboard(v, cls):
    n = 16
    cells = "".join(f"<i class='{'u' if k <= v['max_fret'] else ''}'></i>" for k in range(1, n + 1))
    return f"<div class='fb {cls}' title='左手用到的格子範圍'>{cells}</div>"


def variant_col(sid, key, label, cls):
    v = CV[sid][key]
    return f"""
        <div class="vcol {cls}">
          <div class="track {cls}"><button class="play" data-src="audio/{sid:03d}_{key}.mp3" aria-label="播放 {E(label)}"><span class="ic"></span></button>
            <div class="tinfo"><div class="tname">{E(label)}</div><div class="bar"><div class="fill"></div></div></div></div>
          {fretboard(v, cls)}
          <div class="facts"><span>最高第 <b>{v['max_fret']}</b> 格</span><span>手張 <b>{v['max_span_mm'] / 10:.1f}</b> 公分</span><span>難度 <b>{v['D']:.2f}</b></span></div>
        </div>"""


def block_html(b):
    title, star, sids, lk, rk, (ll, rl), hear, why = b
    cards = "".join(f"""
      <div class="pair"><h4>{E(NAMES[sid][0])} <span class="artist">{E(NAMES[sid][1])}</span></h4>
        <div class="cols">{variant_col(sid, lk, ll, 'c-l')}{variant_col(sid, rk, rl, 'c-r')}</div></div>""" for sid in sids)
    return f"""
  <section class="blk{' star' if star else ''}">
    <h3>{'★ ' if star else ''}{E(title)} <span class="mtag">版本 A・人評最高</span></h3>
    <div class="hear">👂 預期聽到：{E(hear)}</div>
    <div class="why">✋ {E(why)}</div>
    {cards}
  </section>"""


COND_HTML = "".join(block_html(b) for b in BLOCKS)

# ---- unsteady (beginner-like) input: old vs new timing front end (build_unsteady_clips.py) ----
UPATH = os.path.join(args.clips, "clips_unsteady.json")
UNSTEADY_HTML = ""
if os.path.exists(UPATH):
    U = json.load(open(UPATH, encoding="utf-8"))
    um = lambda k, f: sum(e[k][f] for e in U["songs"]) / len(U["songs"])  # noqa: E731

    def ucol(sid, key, label, cls, e):
        return f"""
        <div class="vcol {cls}">
          <div class="track {cls}"><button class="play" data-src="audio/{sid:03d}_u_{key}.mp3" aria-label="播放 {E(label)}"><span class="ic"></span></button>
            <div class="tinfo"><div class="tname">{E(label)}</div><div class="bar"><div class="fill"></div></div></div></div>
          <div class="facts"><span>旋律 <b>{e[key]['MA_h']:.2f}</b></span><span>和弦 <b>{e[key]['CA_h']:.2f}</b></span></div>
        </div>"""

    def ucard(e):
        sid = e["sid"]
        inp = "".join(f"""
      <div class="track v-piano"><button class="play" data-src="audio/{sid:03d}_u_{k}.mp3" aria-label="播放 {E(t)}"><span class="ic"></span></button>
        <div class="tinfo"><div class="tname">{E(t)}</div><div class="bar"><div class="fill"></div></div></div></div>"""
                      for k, t in (("steady", "鋼琴・照譜彈（參考）"), ("beg", "鋼琴・初學者彈（輸入）")))
        return f"""
      <div class="pair"><h4>{E(NAMES[sid][0])} <span class="artist">{E(NAMES[sid][1])}</span></h4>{inp}
        <div class="sub">輸入是 MIDI 檔</div>
        <div class="cols">{ucol(sid, 'midi_old', '舊：照檔案速度', 'c-l', e)}{ucol(sid, 'midi_new', '新：辨識器 → PM2S', 'c-r', e)}</div>
        <div class="sub">輸入是錄音</div>
        <div class="cols">{ucol(sid, 'audio_old', '舊：librosa 抓拍', 'c-l', e)}{ucol(sid, 'audio_new', '新：beat_this ＋ 整理', 'c-r', e)}</div></div>"""

    UNSTEADY_HTML = f"""
<h2>新：拍子不穩的輸入（12-24）</h2>
<div class="legend">把副歌（前面多 4 小節）用模擬的「初學者彈法」重彈：速度忽快忽慢、每個音 ±40 ms、15% 的小節前停頓一下。
再用 <b style="color:var(--b)">版本 B（tmeldq5_llc，客觀指標最高；arrange.py 預設設定）</b> 編曲，只換前處理。吉他一律用穩定速度播放。
旋律 / 和弦 = 跟 POP909 人工標註比對的準確度（0–1，越高越好）。每首只有一次隨機彈法，單首數字波動大，看平均。</div>
<div class="one">平均（6 首）：MIDI 旋律 {um('midi_old', 'MA_h'):.2f} → <b class="b">{um('midi_new', 'MA_h'):.2f}</b>、和弦 {um('midi_old', 'CA_h'):.2f} → <b class="b">{um('midi_new', 'CA_h'):.2f}</b>；
錄音 旋律 {um('audio_old', 'MA_h'):.2f} → <b class="b">{um('audio_new', 'MA_h'):.2f}</b>、和弦 {um('audio_old', 'CA_h'):.2f} → <b class="b">{um('audio_new', 'CA_h'):.2f}</b>。
（較大規模的模擬測試（16 首 × 4 種不穩程度），看的是旋律和弦「抽取」的準確度：MIDI +.028 / +.038，錄音 +.016 / +.017）</div>
<section class="blk">{''.join(ucard(e) for e in sorted(U['songs'], key=lambda e: NAMES[e['sid']][1][-4:]))}
</section>"""


# ---- simplify the piano first (12-25, user idea; build_reduce_clips.py) ----
RPATH = os.path.join(args.clips, "clips_reduce.json")
REDUCE_HTML = ""
if os.path.exists(RPATH):
    R = json.load(open(RPATH, encoding="utf-8"))
    rm = lambda k, f: sum(e[k][f] for e in R["songs"]) / len(R["songs"])  # noqa: E731

    def rcol(sid, key, label, cls, e):
        return f"""
        <div class="vcol {cls}">
          <div class="track {cls}"><button class="play" data-src="audio/{sid:03d}_r_{key}.mp3" aria-label="播放 {E(label)}"><span class="ic"></span></button>
            <div class="tinfo"><div class="tname">{E(label)}</div><div class="bar"><div class="fill"></div></div></div></div>
          <div class="facts"><span>旋律 <b>{e[key]['MA_h']:.2f}</b></span><span>和弦 <b>{e[key]['CA_h']:.2f}</b></span><span>每拍音數 <b>{e[key]['npq']:.1f}</b></span></div>
        </div>"""

    def rcard(e):
        sid = e["sid"]
        inp = "".join(f"""
      <div class="track v-piano"><button class="play" data-src="audio/{sid:03d}_r_{k}.mp3" aria-label="播放 {E(t)}"><span class="ic"></span></button>
        <div class="tinfo"><div class="tname">{E(t)}（每拍 {e[k]['npq']:.1f} 音）</div><div class="bar"><div class="fill"></div></div></div></div>"""
                      for k, t in (("piano_full", "鋼琴・原曲"), ("piano_beg", "鋼琴・簡化後（新系統的輸入）")))
        return f"""
      <div class="pair"><h4>{E(NAMES[sid][0])} <span class="artist">{E(NAMES[sid][1])}</span></h4>{inp}
        <div class="cols">{rcol(sid, 'g_old', '舊：原曲直接編（版本 B）', 'c-l', e)}{rcol(sid, 'g_red_beg', '新：先簡化再編（red_beg）', 'c-r', e)}</div></div>"""

    REDUCE_HTML = f"""
<h2>新：先把鋼琴簡化再編吉他（12-25）</h2>
<div class="legend">想法：初學者彈不完整也聽得出是哪首歌，所以先把鋼琴簡化（只留上面的旋律線＋拍點上的低音，去掉被蓋住的快速內聲部；
規則 p2g/reduce.py 'beg'，沒有調過），再交給模型。新模型用「簡化後的鋼琴」當輸入訓練，但獎勵仍然跟<b>原曲</b>比。
舊 = <b style="color:var(--b)">版本 B（tmeldq5_llc，客觀指標最高）</b>直接吃原曲。副歌 8 小節、穩定速度。
旋律 / 和弦 = 跟 POP909 人工標註（原曲）比對的準確度（0–1，越高越好）；每拍音數越少越簡單。</div>
<div class="one">平均（6 首）：旋律 {rm('g_old', 'MA_h'):.2f} → {rm('g_red_beg', 'MA_h'):.2f}、和弦 {rm('g_old', 'CA_h'):.2f} → {rm('g_red_beg', 'CA_h'):.2f}、
每拍音數 {rm('g_old', 'npq'):.1f} → {rm('g_red_beg', 'npq'):.1f}。客觀分數下降（30 首完整歌曲也一樣：旋律 .77 → .56、和弦 .79 → .72），
但吉他變簡單了；你的假設是「人聽起來可能更好」，這要靠試聽判斷。</div>
<section class="blk">{''.join(rcard(e) for e in sorted(R['songs'], key=lambda e: NAMES[e['sid']][1][-4:]))}
</section>"""

page = f"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>鋼琴 → 吉他 自動編曲 · Demo</title>
<style>
:root {{ --ink:#1b2232; --mut:#646d7e; --line:#e3e6ee; --bg:#f5f6fa; --piano:#6b7280; --a:#e0702a; --b:#2f6fd6; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif; color:var(--ink);
  background:var(--bg); font-size:22px; line-height:1.5; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:0 28px; }}
.hero {{ background:linear-gradient(135deg,#1c2640,#34497a 60%,#8a5228 130%); color:#fff; padding:56px 0 60px; }}
.hero h1 {{ font-size:54px; margin:0 0 10px; }}
.hero p {{ font-size:26px; margin:0; color:#e3e9f6; }}
h2 {{ font-size:34px; margin:52px 0 18px; }}
.grid3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:18px; }}
.vcard {{ background:#fff; border-radius:20px; padding:24px 24px 18px; border-top:8px solid var(--piano); box-shadow:0 2px 10px rgba(20,30,60,.06); }}
.vcard.v-a {{ border-top-color:var(--a); }} .vcard.v-b {{ border-top-color:var(--b); }}
.vcard .t {{ font-size:20px; font-weight:700; color:var(--mut); }}
.vcard h3 {{ font-size:34px; margin:2px 0 4px; }} .v-a h3 {{ color:var(--a); }} .v-b h3 {{ color:var(--b); }}
.vcard code {{ font-family:Menlo,Consolas,monospace; font-size:19px; background:#f0f2f8; padding:2px 8px; border-radius:8px; }}
.vcard ul {{ margin:14px 0 0; padding-left:24px; }} .vcard li {{ margin:8px 0; }}
.one {{ background:#fff; border-radius:20px; padding:22px 28px; font-size:26px; box-shadow:0 2px 10px rgba(20,30,60,.06); }}
.one b.a {{ color:var(--a); }} .one b.b {{ color:var(--b); }}
.songs {{ display:grid; grid-template-columns:repeat(2,1fr); gap:20px; }}
.song {{ background:#fff; border-radius:22px; padding:20px 22px 12px; box-shadow:0 2px 10px rgba(20,30,60,.06); }}
.song header {{ display:flex; align-items:baseline; gap:14px; margin-bottom:6px; }}
.song h3 {{ margin:0; font-size:36px; }} .artist {{ color:var(--mut); font-size:22px; }}
.track {{ display:flex; gap:16px; align-items:center; padding:10px 0; border-top:1px solid var(--line); }}
.play {{ flex:none; width:60px; height:60px; border-radius:50%; border:0; cursor:pointer; background:var(--piano);
  display:grid; place-items:center; transition:transform .1s; }}
.play:hover {{ transform:scale(1.08); }} .v-a .play {{ background:var(--a); }} .v-b .play {{ background:var(--b); }}
.ic {{ width:0; height:0; border-left:18px solid #fff; border-top:12px solid transparent; border-bottom:12px solid transparent; margin-left:5px; }}
.play.on .ic {{ width:18px; height:22px; border:0; margin:0; background:linear-gradient(90deg,#fff 0 35%,transparent 35% 65%,#fff 65%); }}
.tinfo {{ flex:1; }} .tname {{ font-size:24px; font-weight:600; }}
.v-a .tname {{ color:var(--a); }} .v-b .tname {{ color:var(--b); }}
.bar {{ height:8px; background:#edf0f5; border-radius:4px; margin-top:6px; cursor:pointer; }}
.fill {{ height:100%; width:0; border-radius:4px; background:var(--piano); }}
.v-a .fill {{ background:var(--a); }} .v-b .fill {{ background:var(--b); }}
.blk {{ background:#fff; border-radius:22px; padding:22px 24px 10px; margin-bottom:22px; box-shadow:0 2px 10px rgba(20,30,60,.06); }}
.blk.star {{ outline:4px solid #f2c14e; }}
.blk h3 {{ font-size:32px; margin:0 0 10px; }}
.mtag {{ display:inline-block; vertical-align:middle; font-size:20px; font-weight:700; color:#fff; background:var(--a);
  border-radius:999px; padding:4px 14px; margin-left:8px; }}
.hear {{ font-size:28px; font-weight:700; background:#fff6e0; border-radius:14px; padding:12px 18px; }}
.why {{ font-size:21px; color:var(--mut); margin:10px 2px 4px; }}
.pair h4 {{ font-size:28px; margin:16px 0 4px; }}
.cols {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; }}
.vcol .track {{ border-top:0; }}
.c-l .play {{ background:#8a93a5; }} .c-l .fill {{ background:#8a93a5; }} .c-l .tname {{ color:#4b5467; }}
.c-r .play {{ background:#7c4dce; }} .c-r .fill {{ background:#7c4dce; }} .c-r .tname {{ color:#7c4dce; }}
.fb {{ display:grid; grid-template-columns:repeat(16,1fr); gap:3px; margin:4px 0 6px; }}
.fb i {{ height:18px; background:#eceff4; border-radius:3px; }}
.c-l .fb i.u {{ background:#8a93a5; }} .c-r .fb i.u {{ background:#7c4dce; }}
.facts {{ display:flex; gap:18px; font-size:19px; color:var(--mut); flex-wrap:wrap; padding-bottom:10px; }}
.facts b {{ color:var(--ink); font-size:22px; }}
.sub {{ font-size:20px; font-weight:700; color:var(--mut); margin:12px 0 0; }}
.legend {{ font-size:19px; color:var(--mut); margin:-6px 0 16px; }}
footer {{ margin:50px 0 40px; font-size:17px; color:var(--mut); }}
@media (max-width:900px) {{ .grid3, .songs {{ grid-template-columns:1fr; }} .hero h1 {{ font-size:40px; }} }}
</style></head><body>
<section class="hero"><div class="wrap">
  <h1>鋼琴 → 吉他 自動編曲</h1>
  <p>6 首沒訓練過的歌，副歌 20 秒，三個版本對聽。</p>
</div></section>
<main class="wrap">
<h2>三個版本</h2>
<div class="grid3">
  <div class="vcard"><div class="t">原曲</div><h3>鋼琴</h3>
    <ul><li>POP909 鋼琴 MIDI。</li><li>兩個模型拿到的輸入。</li></ul></div>
  <div class="vcard v-a"><div class="t">人評最高</div><h3>版本 A</h3><code>llc_lis3</code>
    <ul><li>B ＋ 200 步聽感 reward（600 步中 dev 最好的一點）。</li><li>音更少、旋律在最上面。</li><li>聽測 3.07 分（舊版 2.67）。</li></ul></div>
  <div class="vcard v-b"><div class="t">客觀指標最高</div><h3>版本 B</h3><code>tmeldq5_llc</code>
    <ul><li>Stage 1 ＋ 規則 reward RL。</li><li>多彈和弦音，和弦最準。</li><li>和弦準確率 .92（A 是 .88）。</li></ul></div>
</div>
<h2>差在哪</h2>
<div class="one">生成流程相同，只差 200 步聽感訓練：<b class="a">A 平均 {A_n:.0f} 個音</b>，<b class="b">B 平均 {B_n:.0f} 個音</b>。</div>
<h2>試聽</h2>
<div class="songs">{''.join(song_card(s) for s in sorted(meta['songs'], key=lambda s: NAMES[s['sid']][1][-4:]))}
</div>
<h2>同一首歌，不同的手</h2>
<div class="legend">這一區全部是 <b style="color:var(--a)">版本 A（llc_lis3，人評最高）</b>，只改使用者給的條件；橫條是左手在指板上用到的格子（第 1–16 格）。</div>
{COND_HTML}
{REDUCE_HTML}
{UNSTEADY_HTML}
<footer>同一吉他音色合成 · POP909 test split · 85M Transformer · 生成設定同第二輪聽測</footer>
</main>
<script>
let cur = null;
function stop() {{ if (cur) {{ cur.a.pause(); cur.b.classList.remove("on"); }} cur = null; }}
document.querySelectorAll(".track").forEach(tr => {{
  const b = tr.querySelector(".play"), fill = tr.querySelector(".fill"), bar = tr.querySelector(".bar");
  const a = new Audio(b.dataset.src); a.preload = "auto";
  a.addEventListener("timeupdate", () => {{ fill.style.width = (100 * a.currentTime / (a.duration || 1)) + "%"; }});
  a.addEventListener("ended", () => {{ b.classList.remove("on"); fill.style.width = "0"; cur = null; }});
  const start = () => {{ stop(); a.play(); b.classList.add("on"); cur = {{ a, b }}; }};
  b.addEventListener("click", () => {{ if (cur && cur.a === a) stop(); else start(); }});
  bar.addEventListener("click", e => {{
    const r = bar.getBoundingClientRect(), go = () => {{ a.currentTime = (e.clientX - r.left) / r.width * a.duration; }};
    if (!(cur && cur.a === a)) start();
    if (a.readyState >= 1) go(); else a.addEventListener("loadedmetadata", go, {{ once: true }});
  }});
}});
</script>
</body></html>
"""
open(os.path.join(args.out, "index.html"), "w", encoding="utf-8").write(page)
print(os.path.join(args.out, "index.html"))
