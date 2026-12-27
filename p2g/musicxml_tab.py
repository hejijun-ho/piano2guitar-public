"""GAPS MusicXML (TAB staff with <technical><string>/<fret>) -> Tab, and Tab -> MusicXML."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter

from .guitar import STANDARD_TUNING, pitch_of
from .score import Bar, Tab, TabNote, snap

_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _pitch(el) -> int | None:
    if el is None:
        return None
    step = (el.findtext("step") or el.findtext("tuning-step") or "").strip()
    octv = (el.findtext("octave") or el.findtext("tuning-octave") or "").strip()
    alter = (el.findtext("alter") or el.findtext("tuning-alter") or "0").strip() or "0"
    if step not in _STEP or not octv:
        return None
    return 12 * (int(octv) + 1) + _STEP[step] + int(round(float(alter)))


def _read_tuning(part) -> tuple[tuple, int]:
    for sd in part.iter("staff-details"):
        lines = int(sd.findtext("staff-lines") or 6)
        if lines != 6:
            continue
        tun = list(STANDARD_TUNING)
        for st in sd.findall("staff-tuning"):
            line = int(st.get("line"))
            p = _pitch(st)
            if p is not None:
                tun[lines + 1 - line] = p
        capo = int(sd.findtext("capo") or 0)
        return tuple(tun), capo
    return STANDARD_TUNING, 0


def _meters_and_tempo(parts) -> tuple[list[tuple[int, int] | None], float | None]:
    """Time signature changes per measure index, taken from any part (GAPS TAB parts often omit <time>)."""
    n = max(len(p.findall("measure")) for p in parts)
    meters: list[tuple[int, int] | None] = [None] * n
    tempo = None
    for p in parts:
        for i, meas in enumerate(p.findall("measure")):
            for t in meas.iter("time"):
                try:
                    m = (int(t.findtext("beats").split("+")[0]), int(t.findtext("beat-type")))
                except (ValueError, AttributeError):
                    continue
                if meters[i] is None:
                    meters[i] = m
            for snd in meas.iter("sound"):
                if snd.get("tempo") and tempo is None:
                    tempo = float(snd.get("tempo"))
    return meters, tempo


def parse_tab(path: str, tempo_default: float = 100.0) -> Tab:
    root = ET.parse(path).getroot()
    parts = root.findall("part")
    part = max(parts, key=lambda p: sum(1 for _ in p.iter("fret")))
    tuning, capo = _read_tuning(part)
    meters, tempo = _meters_and_tempo(parts)

    divisions = 1
    num, den = 4, 4
    bars: list[Bar] = []
    notes: list[TabNote] = []
    seen: dict = {}
    stats = Counter()
    bar_start = 0.0

    for mi, meas in enumerate(part.findall("measure")):
        if meters[mi] is not None:
            num, den = meters[mi]
        cursor = 0  # in divisions, relative to measure start
        last_onset = 0
        max_cursor = 0
        for el in meas:
            tag = el.tag
            if tag == "attributes":
                d = el.findtext("divisions")
                if d:
                    divisions = int(float(d))
            elif tag == "backup":
                cursor -= int(float(el.findtext("duration")))
            elif tag == "forward":
                cursor += int(float(el.findtext("duration")))
                max_cursor = max(max_cursor, cursor)
            elif tag == "note":
                is_chord = el.find("chord") is not None
                grace = el.find("grace") is not None
                dur = int(float(el.findtext("duration") or 0))
                onset = last_onset if is_chord else cursor
                if not is_chord and not grace:
                    cursor += dur
                    max_cursor = max(max_cursor, cursor)
                last_onset = onset
                if grace or el.find("rest") is not None:
                    if grace:
                        stats["grace"] += 1
                    continue
                tech = el.find("notations/technical")
                if tech is None or tech.findtext("fret") is None or tech.findtext("string") is None:
                    continue
                s, f = int(tech.findtext("string")), int(tech.findtext("fret"))
                if not (1 <= s <= 6) or f < 0:
                    stats["bad_sf"] += 1
                    continue
                p = pitch_of(s, f, tuning, capo)
                written = _pitch(el.find("pitch"))
                if written is not None and written != p:
                    stats["pitch_mismatch"] += 1
                on_q = snap(bar_start + onset / divisions)
                dur_q = dur / divisions
                ties = [t.get("type") for t in el.findall("tie")]
                if "stop" in ties:
                    prev = next((n for n in reversed(notes) if n.string == s and n.pitch == p
                                 and abs(n.onset + n.dur - on_q) < 0.1), None)
                    if prev is not None:
                        prev.dur = snap(on_q + dur_q - prev.onset)
                        stats["tie_merged"] += 1
                        continue
                key = (on_q, s)
                if key in seen:
                    stats["dup_same" if seen[key] == f else "dup_conflict"] += 1
                    continue
                seen[key] = f
                notes.append(TabNote(on_q, max(snap(dur_q), 1 / 12), s, f, p))
                stats["notes"] += 1
        nominal = num * 4.0 / den
        actual = max_cursor / divisions
        length = actual if meas.get("implicit") == "yes" and 0 < actual < nominal else nominal
        bars.append(Bar(bar_start, length, num, den))
        bar_start += length

    notes.sort(key=lambda n: (n.onset, -n.string))
    return Tab(notes, bars, tuning, capo, tempo or tempo_default, meta={"path": path, "stats": dict(stats)})


def tab_to_musicxml(tab: Tab, title: str = "p2g") -> str:
    """Minimal single-staff TAB MusicXML writer (gate check (v): output must convert to MusicXML)."""
    div = 12
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<score-partwise version="3.1">', f"<work><work-title>{title}</work-title></work>",
             '<part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>',
             '<part id="P1">']
    names = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
    alters = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    for bi, bar in enumerate(tab.bars):
        lines.append(f'<measure number="{bi + 1}">')
        if bi == 0:
            tun = "".join(
                f'<staff-tuning line="{7 - s}"><tuning-step>{names[tab.tuning[s] % 12]}</tuning-step>'
                + (f"<tuning-alter>{alters[tab.tuning[s] % 12]}</tuning-alter>" if alters[tab.tuning[s] % 12] else "")
                + f"<tuning-octave>{tab.tuning[s] // 12 - 1}</tuning-octave></staff-tuning>" for s in range(6, 0, -1))
            lines.append(f"<attributes><divisions>{div}</divisions><time><beats>{bar.num}</beats>"
                         f"<beat-type>{bar.den}</beat-type></time><clef><sign>TAB</sign><line>5</line></clef>"
                         f"<staff-details><staff-lines>6</staff-lines>{tun}"
                         + (f"<capo>{tab.capo}</capo>" if tab.capo else "") + "</staff-details></attributes>")
        bnotes = [n for n in tab.notes if bar.start - 1e-6 <= n.onset < bar.start + bar.length - 1e-6]
        cursor = 0
        groups: dict[int, list[TabNote]] = {}
        for n in bnotes:
            groups.setdefault(int(round((n.onset - bar.start) * div)), []).append(n)
        for pos in sorted(groups):
            if pos > cursor:
                lines.append(f"<forward><duration>{pos - cursor}</duration></forward>")
            elif pos < cursor:
                lines.append(f"<backup><duration>{cursor - pos}</duration></backup>")
            g = groups[pos]
            dmax = 0
            for k, n in enumerate(g):
                d = max(1, int(round(n.dur * div)))
                dmax = max(dmax, d) if k else d
                al = alters[n.pitch % 12]
                lines.append("<note>" + ("<chord/>" if k else "")
                             + f"<pitch><step>{names[n.pitch % 12]}</step>" + (f"<alter>{al}</alter>" if al else "")
                             + f"<octave>{n.pitch // 12 - 1}</octave></pitch><duration>{d}</duration>"
                             f"<notations><technical><string>{n.string}</string><fret>{n.fret}</fret>"
                             "</technical></notations></note>")
            cursor = pos + int(round(g[0].dur * div))
        lines.append("</measure>")
    lines.append("</part></score-partwise>")
    return "\n".join(lines)
