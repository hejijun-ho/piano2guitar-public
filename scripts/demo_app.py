"""Interactive end-to-end demo: piano MIDI or AUDIO in, guitar tab + audio out, with automatic checks.

    python scripts/demo_app.py                 # -> http://127.0.0.1:7860 (local only)
    python scripts/demo_app.py --share_lan     # listen on 0.0.0.0 (your LAN), still no public link

Input  : a piano MIDI (POP909-style or any piano MIDI), a piano recording (wav / mp3 / m4a / flac: transcribed
         with Basic Pitch + beat tracking), or one of the POP909 test songs (then also scored against the human
         melody / chord annotations).
Modes  : difficulty (beginner / intermediate / advanced), hand limits (max stretch, barre, highest fret), melody lock,
         chord source (rule E or the learned chord recogniser), melody source (skyline or learned extractor),
         candidates per segment, beat source (auto: audio -> beat_this + fix_beats; MIDI -> its own tempo
         if steady, else PM2S; p2g/frontend.py).
Output : piano audio (input), guitar audio (same soundfont), ASCII tab, MusicXML (MuseScore / Guitar Pro) and MIDI,
         and the stand-ins for people we do not have:
           virtual guitarist  Viterbi left-hand fingering with GAPS-calibrated stretch / speed: playable share,
                              stretch, hand speed, barre, position, difficulty (ours + other papers' measures)
           virtual listener   Basic Pitch listens to both recordings: chroma similarity and how much of the
                              piano's tune is heard in the guitar
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from p2g import e2e  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/tmeldq5_llc/best.pt")
ap.add_argument("--chord_ckpt", default="runs/chord_e200_d384_c256/best.pt")
ap.add_argument("--melody_ckpt", default="runs/melody_ext5bp/best.pt")
ap.add_argument("--melody_thr", type=float, default=0.08)
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--share_lan", action="store_true")
args = ap.parse_args()

import gradio as gr  # noqa: E402

e2e.get_model(args.ckpt)  # load once (and fork the scoring pool first)
POP = {}
try:
    from p2g.splits import pop909_items
    for sid, mid, csv in pop909_items("test"):
        POP[f"POP909 #{sid:03d} (test)"] = (mid, csv)
except Exception:
    pass

DIFF = {"不指定": None, "初學 beg": "beg", "中等 int": "int", "進階 adv": "adv"}
SPAN = {"不限": None, "60 mm（手小）": "60", "70 mm": "70", "80 mm": "80", "90 mm": "90"}
FRET = {"不限": None, "5": "5", "7": "7", "9": "9", "12": "12"}


def run(upload, pop_song, max_bars, diff, span, barre, maxfret, lock, chord_src, mel_src, G, beats):
    t0 = time.time()
    work = tempfile.mkdtemp(prefix="p2g_demo_")
    ref = None
    if upload is not None:
        src = upload if isinstance(upload, str) else upload.name
        path = os.path.join(work, "input" + os.path.splitext(src)[1].lower())
        shutil.copy(src, path)
    elif pop_song:
        from p2g.pop909 import parse_pop909
        mid, csv = POP[pop_song]
        path = os.path.join(work, "input.mid")
        shutil.copy(mid, path)
        ref = parse_pop909(mid, csv)
    else:
        raise gr.Error("請上傳一個 MIDI / 音檔，或選一首 POP909 測試曲。")
    is_audio = os.path.splitext(path)[1] in e2e.AUDIO_EXT
    ps, info = e2e.load_input(path, beats="oracle" if (beats == "已知速度" and ref is not None) else "beatthis_fix",
                              tempo=ref.tempo if ref is not None else None, cache_dir=work,
                              midi_front="nominal" if beats == "已知速度" else "auto")
    if max_bars and max_bars < len(ps.bars):
        from p2g.score import PianoScore
        end = ps.bars[int(max_bars) - 1].start + ps.bars[int(max_bars) - 1].length
        ps = PianoScore([n for n in ps.notes if n.onset < end], ps.bars[:int(max_bars)], ps.tempo, ps.chords,
                        [n for n in ps.melody_track if n.onset < end], ps.meta)
        if ref is not None:
            from p2g.score import PianoScore as P
            rend = ref.bars[min(int(max_bars), len(ref.bars)) - 1]
            rend = rend.start + rend.length
            ref = P([n for n in ref.notes if n.onset < rend], ref.bars[:int(max_bars)], ref.tempo,
                    [c for c in ref.chords if c[0] < rend], [n for n in ref.melody_track if n.onset < rend], ref.meta)
    cond = {k: v for k, v in (("diff", DIFF[diff]), ("span", SPAN[span]), ("barre", "no" if barre == "不用封閉和弦" else None),
                              ("maxfret", FRET[maxfret])) if v}
    tab, segs, picks, rep = e2e.arrange_score(
        ps, args.ckpt, cond, G=int(G), lock=bool(lock),
        chord_ckpt=args.chord_ckpt if chord_src.startswith("learned") and os.path.exists(args.chord_ckpt) else None,
        melody_ckpt=args.melody_ckpt if mel_src.startswith("learned") and os.path.exists(args.melody_ckpt) else None,
        melody_thr=args.melody_thr)
    sec = e2e.seconds_of(ps, info)
    gmid = e2e.write_tab_midi(tab, os.path.join(work, "guitar.mid"), sec)
    gwav = e2e.render(gmid, os.path.join(work, "guitar.wav"))
    if is_audio:
        pwav = os.path.join(work, "piano.wav")
        e2e.subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ar", "44100", pwav], check=True)
    else:
        pwav = e2e.render(path, os.path.join(work, "piano.wav"), program=0)
    from p2g.musicxml_tab import tab_to_musicxml
    xml = os.path.join(work, "guitar.musicxml")
    open(xml, "w").write(tab_to_musicxml(tab, os.path.splitext(os.path.basename(path))[0]))
    checks = {"condition": cond or "none", "input": info, "segments": len(segs),
              "virtual_guitarist": e2e.guitar_checks(tab),
              "virtual_listener": e2e.audio_checks(pwav, gwav),
              "content_vs_E (our extractor)": {k: round(rep[k], 3) for k in ("MA", "CA", "CC")},
              "seams": {k: round(rep[k], 3) for k in ("move_mm_join", "move_mm_within", "octave_jump_join",
                                                       "octave_jump_within") if k in rep}}
    if ref is not None:
        checks["content_vs_human_annotation"] = e2e.content_scores(ref, e2e.notes_to_ref_grid(tab.notes, sec, ref))
    checks["seconds"] = round(time.time() - t0, 1)
    files = [xml, gmid] + ([os.path.join(work, "transcription.mid")] if is_audio else [])
    vg = checks["virtual_guitarist"]
    head = (f"**{vg['verdict']}** · 可彈比例 {vg['playable_share']:.0%} · 難度 D {vg['D']}（{vg['level_by_D']}）· "
            f"最大伸展 {vg['max_stretch_mm']} mm · 平均把位 {vg['mean_fret']} · "
            f"聽感：chroma {checks['virtual_listener']['chroma_cos']}（錯位基準 "
            f"{checks['virtual_listener']['chroma_cos_shifted4s']}），旋律聽得到 {checks['virtual_listener']['tune_heard_F1']}")
    return pwav, gwav, head, "```\n" + e2e.ascii_tab(tab) + "\n```", json.dumps(checks, ensure_ascii=False, indent=1), files


with gr.Blocks(title="piano2guitar demo") as demo:
    gr.Markdown("## 鋼琴 → 吉他 自動編曲（端對端）\n上傳鋼琴 MIDI 或錄音，或選一首 POP909 測試曲；調整條件後按「編曲」。"
                "模型：`" + args.ckpt + "`。整首歌在 Apple M4 約 1–2 分鐘，可先用「只取前 N 小節」試。")
    with gr.Row():
        with gr.Column():
            upload = gr.File(label="鋼琴 MIDI 或錄音（wav/mp3/m4a/flac）",
                             file_types=[".mid", ".midi", ".wav", ".mp3", ".m4a", ".flac", ".ogg"])
            pop = gr.Dropdown(list(POP), label="或：POP909 測試曲（會再對人工標註計分）", value=None)
            max_bars = gr.Slider(0, 200, value=32, step=4, label="只取前 N 小節（0 = 整首）")
            diff = gr.Radio(list(DIFF), value="不指定", label="難度")
            span = gr.Radio(list(SPAN), value="不限", label="手的最大伸展")
            barre = gr.Radio(["允許封閉和弦", "不用封閉和弦"], value="允許封閉和弦", label="封閉和弦")
            maxfret = gr.Radio(list(FRET), value="不限", label="最高把位（格）")
            lock = gr.Checkbox(False, label="旋律鎖定（每個旋律音都要彈到）")
            chord_src = gr.Radio(["rule E（預設）", "learned chord recogniser"], value="rule E（預設）", label="和弦辨識")
            mel_src = gr.Radio(["learned melody extractor（預設）", "skyline"], value="learned melody extractor（預設）", label="旋律擷取")
            G = gr.Slider(1, 8, value=4, step=1, label="每段候選數 G（越多越好但越慢）")
            beats = gr.Radio(["自動節拍追蹤", "已知速度"], value="自動節拍追蹤",
                             label="節拍：自動 = 錄音用 beat_this；MIDI 若拍子不穩則用 PM2S 重抓拍點（『已知速度』= 照檔案速度）")
            go = gr.Button("編曲", variant="primary")
        with gr.Column():
            a_in = gr.Audio(label="輸入（鋼琴）", type="filepath")
            a_out = gr.Audio(label="輸出（吉他，同一套音色）", type="filepath")
            head = gr.Markdown()
            tab_md = gr.Markdown(label="TAB")
            checks = gr.Code(label="自動檢查（virtual guitarist / listener / 內容分數）", language="json")
            files = gr.File(label="下載：MusicXML / MIDI / 轉譜結果", file_count="multiple")
    go.click(run, [upload, pop, max_bars, diff, span, barre, maxfret, lock, chord_src, mel_src, G, beats],
             [a_in, a_out, head, tab_md, checks, files])

demo.queue(default_concurrency_limit=1).launch(server_name="0.0.0.0" if args.share_lan else "127.0.0.1",
                                               server_port=args.port, share=False)
