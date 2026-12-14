#!/usr/bin/env python3
"""Extract the exact note events of the band from render_band.py.

Instead of re-typing the arrangement, this imports the real render_band
module with the audio-writing tail stubbed out, then reconstructs
(channel, key, velocity, start_sec, dur_sec) notes from its event stream
and writes jazz_song/band_notes.json (+ per-instrument MIDI for reference).
"""
import importlib.util
import json
import os
import types
import unittest.mock as mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---- stub wave.open so importing render_band never touches band.wav ----
class _DummyWave:
    def setnchannels(self, n): pass
    def setsampwidth(self, n): pass
    def setframerate(self, f): pass
    def writeframes(self, b): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False

import wave as _wave
_real_open = _wave.open
_wave.open = lambda *a, **k: _DummyWave()

spec = importlib.util.spec_from_file_location("render_band", os.path.join(HERE, "render_band.py"))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)   # runs the arrangement; audio render + DSP still happen but output is stubbed

_wave.open = _real_open

events = rb.events
SR, BPM = rb.SR, rb.BPM
BEAT, BAR = rb.BEAT, rb.BAR
TOTAL_BARS = rb.TOTAL_BARS

# ---- pair on/off events into notes ----
# events: (t_sec, "on", (ch, key, vel)) | (t_sec, "off", (ch, key)) | (t_sec, "pc", (ch, prog))
import collections
pending = collections.defaultdict(list)   # (ch,key) -> queue of on-events
notes = []                               # (ch, key, vel, start, dur)
for t, kind, args in sorted(events, key=lambda e: e[0]):
    if kind == "on":
        pending[(args[0], args[1])].append((t, args[2]))
    elif kind == "off":
        q = pending[(args[0], args[1])]
        if q:
            t_on, vel = q.pop(0)
            notes.append((args[0], args[1], vel, t_on, t - t_on))

INSTR = {0: "piano", 1: "bass", 2: "tenor_sax", 9: "drums"}
by_inst = {name: [] for name in INSTR.values()}
for ch, key, vel, t0, dur in notes:
    by_inst[INSTR[ch]].append({
        "start": round(t0, 4), "dur": round(dur, 4),
        "key": key, "vel": vel,
        "beat": round(t0 / BEAT, 4),            # absolute beat position
        "bar": round(t0 / BAR, 4),
    })

out = {
    "meta": {
        "bpm": BPM, "beat_sec": BEAT, "bar_sec": BAR,
        "swing_ratio": rb.SWING, "total_bars": TOTAL_BARS,
        "key": "Bb", "prog": rb.PROG,
    },
    "instruments": by_inst,
}
with open(os.path.join(HERE, "band_notes.json"), "w") as f:
    json.dump(out, f, indent=1)

for name, lst in by_inst.items():
    print(f"{name:>10}: {len(lst):4d} notes")
print(f"total: {len(notes)} notes, {TOTAL_BARS} bars @ {BPM} BPM -> band_notes.json")