#!/usr/bin/env python3
"""Build the full 'Brown Sheen Shuffle' score (piano, bass, tenor sax, drums,
vocals + lyrics) from the extracted note data, and export MusicXML + MIDI.

Inputs (produced by extract_notes.py and transcribe_vocals.py):
  jazz_song/band_notes.json   exact band notes from render_band.py
  jazz_song/vocal_notes.json  Praat-transcribed vocal melody + syllables
Outputs:
  jazz_song/brown_sheen_shuffle.musicxml
  jazz_song/brown_sheen_shuffle.mid
"""
import json
import math
import os
from collections import defaultdict

from music21 import (stream, note, chord, instrument, clef, tempo, meter,
                     key, harmony, pitch, metadata, expressions)

HERE = os.path.dirname(os.path.abspath(__file__))
BEAT = 0.6
BAR = 4 * BEAT
TOTAL_BARS = 40

# Bb-blues friendly spelling (flats on the flat side, F# for the dim chord)
PC_NAMES = {0: 'C', 1: 'Db', 2: 'D', 3: 'Eb', 4: 'E', 5: 'F',
            6: 'F#', 7: 'G', 8: 'Ab', 9: 'A', 10: 'Bb', 11: 'B'}


def midi_to_pitch(m):
    return pitch.Pitch(f"{PC_NAMES[m % 12]}{m // 12 - 1}")


def unswing(beat):
    """Rendered beats put offbeat eighths at 2/3; notate them as straight eighths."""
    f = beat - math.floor(beat)
    if abs(f - 2.0 / 3.0) < 0.08:
        return math.floor(beat) + 0.5
    return round(beat * 2) / 2


def qdur(dur_sec, grid=0.5):
    return max(grid, round(dur_sec / BEAT / grid) * grid)


def chord_for_bar(i):
    if i >= 39:
        return "Bb9"
    if i < 2 or i == 38:
        return "Bb7"
    return PROG[(i - 2) % 12]


band = json.load(open(os.path.join(HERE, "band_notes.json")))
vocal = json.load(open(os.path.join(HERE, "vocal_notes.json")))
PROG = band["meta"]["prog"]

# ---------------------------------------------------------------- parts
def get_instr(cls_name):
    try:
        return getattr(instrument, cls_name)()
    except Exception:
        return None


def make_part(name, instr, clef_obj):
    p = stream.Part()
    p.partName = name
    if instr is not None:
        try:
            p.insert(0, instr)
        except Exception:
            pass
    p.insert(0, clef_obj)
    return p


s = stream.Score()
s.metadata = metadata.Metadata()
s.metadata.title = "Brown Sheen Shuffle"
s.metadata.composer = "sussjb99"

# ---- Piano (comping chords) ----
piano = make_part("Piano", instrument.Piano(), clef.TrebleClef())
groups = defaultdict(list)
for n in band["instruments"]["piano"]:
    groups[unswing(n["beat"])].append(n)
for off in sorted(groups):
    ns = groups[off]
    dur = qdur(max(n["dur"] for n in ns))
    if len(ns) == 1:
        el = note.Note(midi_to_pitch(ns[0]["key"]))
    else:
        el = chord.Chord([midi_to_pitch(n["key"]) for n in ns])
    el.quarterLength = dur
    piano.insert(off, el)
# chord symbols on top
for i in range(TOTAL_BARS):
    try:
        piano.insert(i * 4, harmony.ChordSymbol(chord_for_bar(i)))
    except Exception:
        pass
s.insert(0, piano)

# ---- Bass (walking line) ----
bass = make_part("Bass", instrument.Contrabass(), clef.BassClef())
for n in band["instruments"]["bass"]:
    el = note.Note(midi_to_pitch(n["key"]))
    el.quarterLength = qdur(n["dur"])
    bass.insert(unswing(n["beat"]), el)
s.insert(0, bass)

# ---- Tenor sax (concert pitch) ----
sax = make_part("Tenor Sax", get_instr("TenorSaxophone"), clef.TrebleClef())
for n in band["instruments"]["tenor_sax"]:
    el = note.Note(midi_to_pitch(n["key"]))
    el.quarterLength = qdur(n["dur"])
    sax.insert(unswing(n["beat"]), el)
s.insert(0, sax)

# ---- Drums (GM percussion) ----
drums = make_part("Drums", instrument.Percussion(), clef.PercussionClef())
for n in band["instruments"]["drums"]:
    el = note.Note()
    el.pitch = pitch.Pitch(midi=n["key"])
    el.quarterLength = 0.5
    drums.insert(unswing(n["beat"]), el)
s.insert(0, drums)

# ---- Vocals (with lyrics) ----
def force_align(notes, syls):
    """Split/merge so there is exactly one note per syllable (absolute beats)."""
    absn = [{"a0": n["bar"] * 4 + n["beat"], "a1": n["bar"] * 4 + n["beat"] + n["dur"],
             "midi": n["midi"]} for n in notes]
    n_syl = len(syls)
    while len(absn) < n_syl:
        idx = max(range(len(absn)), key=lambda i: absn[i]["a1"] - absn[i]["a0"])
        n = absn[idx]
        mid = (n["a0"] + n["a1"]) / 2
        absn[idx:idx + 1] = [{"a0": n["a0"], "a1": mid, "midi": n["midi"]},
                             {"a0": mid, "a1": n["a1"], "midi": n["midi"]}]
    while len(absn) > n_syl:
        idx = min(range(len(absn)), key=lambda i: absn[i]["a1"] - absn[i]["a0"])
        n = absn[idx]
        cands = [j for j in (idx - 1, idx + 1) if 0 <= j < len(absn)]
        j = max(cands, key=lambda k: absn[k]["a1"] - absn[k]["a0"])
        m = absn[j]
        keep, gone = (m, n) if (m["a1"] - m["a0"]) >= (n["a1"] - n["a0"]) else (n, m)
        new = {"a0": min(keep["a0"], gone["a0"]), "a1": max(keep["a1"], gone["a1"]),
               "midi": keep["midi"]}
        absn = [x for k, x in enumerate(absn) if k not in (idx, j)]
        absn.append(new)
        absn.sort(key=lambda x: x["a0"])
    out = []
    for n in absn:
        bar = int(n["a0"] // 4)
        out.append({"bar": bar, "beat": n["a0"] - bar * 4,
                    "dur": n["a1"] - n["a0"], "midi": n["midi"]})
    return out


def grid_and_sequence(aligned):
    """Snap note starts/ends to the 0.25-beat grid and enforce a strictly
    sequential monophonic line, so no two vocal notes overlap (overlapping
    notes make engravers drop/reorder lyrics)."""
    items = sorted(aligned, key=lambda n: n["bar"] * 4 + n["beat"])
    out = []
    prev_end = None
    for n in items:
        a0 = round((n["bar"] * 4 + n["beat"]) * 4) / 4
        a1 = round((n["bar"] * 4 + n["beat"] + n["dur"]) * 4) / 4
        if a1 <= a0:
            a1 = a0 + 0.25
        if prev_end is not None and a0 < prev_end:
            a0 = prev_end
            a1 = max(a1, a0 + 0.25)
        out.append((a0, a1, n["midi"]))
        prev_end = a1
    return out


voc = make_part("Vocal", get_instr("Voice"), clef.TrebleClef())
for key_name in ["A1", "A1p", "B1", "A2", "A2p", "B2", "A3", "B3"]:
    ph = vocal[key_name]
    aligned = force_align(ph["notes"], ph["syllables"])
    seq = grid_and_sequence(aligned)
    for (a0, a1, m), syl in zip(seq, ph["syllables"]):
        el = note.Note(midi_to_pitch(m))
        el.quarterLength = a1 - a0
        el.lyric = syl
        voc.insert(a0, el)
s.insert(0, voc)

# ---- global markings on the top part ----
piano.insert(0, tempo.MetronomeMark(number=100))
piano.insert(0, meter.TimeSignature("4/4"))
piano.insert(0, key.Key("Bb"))
try:
    piano.insert(0, expressions.Expression("swing"))
except Exception:
    pass

# ---------------------------------------------------------------- export
xml_path = os.path.join(HERE, "brown_sheen_shuffle.musicxml")
mid_path = os.path.join(HERE, "brown_sheen_shuffle.mid")
s.write("musicxml", fp=xml_path)
s.write("midi", fp=mid_path)
print(f"parts: {[p.partName for p in s.parts]}")
print(f"wrote {xml_path}")
print(f"wrote {mid_path}")