#!/usr/bin/env python3
"""Render the jazz band (piano, bass, tenor sax, drums) as four dry stems
using libfluidsynth with high-resolution soundfonts:

  - FluidR3_GM.sf2        for piano (GM 0), upright bass (GM 32), tenor sax (GM 66)
  - Blonde_Bop_HR (AVL)   for the jazz drum kit (channel 9, bank 0)

If a soundfont is missing, it falls back to the system TimGM6mb.sf2.

Canonical note data lives in `events` (clean grid times) -- extract_notes.py
imports this module and reads it, and the score pipeline downstream depends on
it. Performance humanization is applied ONLY when building the per-stem
synthesis event streams:

  - deterministic Gaussian micro-timing jitter (note on+off shifted together,
    durations preserved) so nothing hits on a robotic grid
  - swing ratio 0.60 (triplet-feel swing; offbeat eighths land at 60% of the
    beat, inside the natural 58-62% window)
  - dynamic accents: walking bass pushes on the "2" and "4", pedal-hat chick
    accents on 2 and 4, piano top melody voices speak slightly louder
  - tenor sax expression: MIDI CC11 swells on sustained notes and subtle
    pitch-bend scoops (-35..-50 cents -> 0 over 60 ms) at phrase starts

Outputs (dry, 44.1 kHz stereo; mix.py combines them into band.wav):
  jazz_song/stem_piano.wav
  jazz_song/stem_bass.wav
  jazz_song/stem_sax.wav
  jazz_song/stem_drums.wav
"""
import ctypes, math, os, random, wave
import numpy as np
from ctypes import c_void_p, c_char_p, c_int, c_uint, c_float, c_double, POINTER

random.seed(11)
HERE = os.path.dirname(os.path.abspath(__file__))
SR = 44100
BPM = 100.0
BEAT = 60.0 / BPM          # 0.6 s
BAR = 4 * BEAT             # 2.4 s
SWING = 0.60               # offbeat eighth lands at 60% of the beat (triplet swing)

SOUNDFONT_DIR = os.path.join(HERE, "soundfonts")
FLUID_FONT = os.path.join(SOUNDFONT_DIR, "FluidR3_GM.sf2")
DRUM_FONT = os.path.join(SOUNDFONT_DIR, "Blonde_Bop_HR_LV2.sf2")
FALLBACK_FONT = "/usr/share/sounds/sf2/TimGM6mb.sf2"

lib = ctypes.CDLL("libfluidsynth.so.3")
lib.new_fluid_settings.restype = c_void_p
lib.new_fluid_synth.argtypes = [c_void_p]; lib.new_fluid_synth.restype = c_void_p
lib.fluid_settings_setnum.argtypes = [c_void_p, c_char_p, c_double]
lib.fluid_synth_sfload.argtypes = [c_void_p, c_char_p, c_int]
lib.fluid_synth_sfload.restype = c_int
lib.fluid_synth_program_change.argtypes = [c_void_p, c_int, c_int]
lib.fluid_synth_program_select.argtypes = [c_void_p, c_int, c_int, c_uint, c_uint]
lib.fluid_synth_program_select.restype = c_int
lib.fluid_synth_noteon.argtypes = [c_void_p, c_int, c_int, c_int]
lib.fluid_synth_noteoff.argtypes = [c_void_p, c_int, c_int]
lib.fluid_synth_cc.argtypes = [c_void_p, c_int, c_int, c_int]
lib.fluid_synth_pitch_bend.argtypes = [c_void_p, c_int, c_int]
lib.fluid_synth_write_float.argtypes = [c_void_p, c_int, POINTER(c_float), c_int, c_int, POINTER(c_float), c_int, c_int]


def make_synth(font, ch=None, prog=None, bank=None):
    """Create a fluidsynth synth with `font` loaded, selecting the instrument
    for channel `ch` (bank=None -> plain program change, e.g. GM melodic)."""
    settings = lib.new_fluid_settings()
    lib.fluid_settings_setnum(settings, b"synth.sample-rate", float(SR))
    lib.fluid_settings_setnum(settings, b"synth.gain", 0.5)
    s = lib.new_fluid_synth(settings)
    fid = lib.fluid_synth_sfload(s, font.encode(), 1)
    if fid < 0:
        raise RuntimeError(f"failed to load soundfont: {font}")
    if bank is not None:
        if lib.fluid_synth_program_select(s, ch, fid, bank, prog) != 0:
            raise RuntimeError(f"program_select failed for {font} ch{ch}")
    elif ch is not None:
        lib.fluid_synth_program_change(s, ch, prog)
    return s


_use_fluid = os.path.exists(FLUID_FONT)
_use_avl = os.path.exists(DRUM_FONT)
if not _use_fluid:
    print("warning: FluidR3_GM.sf2 not found; falling back to TimGM6mb.sf2")
if not _use_avl:
    print("warning: AVL drum soundfont not found; using GM drum kit")
_mel_font = FLUID_FONT if _use_fluid else FALLBACK_FONT
_drum_font = DRUM_FONT if _use_avl else FALLBACK_FONT

# One synth per stem so each instrument renders independently (no voice
# stealing between instruments, fully deterministic).
piano_synth = make_synth(_mel_font, ch=0, prog=0)                 # acoustic grand
bass_synth = make_synth(_mel_font, ch=1, prog=32)                 # acoustic (upright) bass
sax_synth = make_synth(_mel_font, ch=2, prog=66)                  # tenor sax
drums_synth = make_synth(_drum_font, ch=9, prog=0,
                         bank=0 if _use_avl else None)            # AVL jazz kit

events = []  # canonical note data: (time_sec, kind, args) -- read by extract_notes.py
def on(ch, key, vel, t, dur):
    events.append((t, "on", (ch, key, vel)))
    events.append((t + dur, "off", (ch, key)))
def pc(ch, prog, t):
    events.append((t, "pc", (ch, prog)))

def sw(beat):
    f = beat - math.floor(beat)
    if abs(f - 0.5) < 1e-6:
        return math.floor(beat) + SWING
    return beat

def bt(bar, beat):
    return (bar * 4 + sw(beat)) * BEAT

# ---------------- harmony ----------------
PROG = ["Bb7","Eb9","Bb7","Bb7","Gm7","C7","F#dim","Bb7","Eb9","Bb7","F7","Bb7"]
VOIC = {
    "Bb7":  [62, 65, 68],
    "Eb9":  [55, 58, 61, 65],
    "Gm7":  [58, 62, 65],
    "C7":   [64, 67, 70],
    "F#dim":[57, 60, 63],
    "F7":   [57, 60, 63],
    "Bb9":  [58, 62, 65, 68, 72],
}
ROOTS = [46, 51, 46, 46, 43, 48, 42, 46, 51, 46, 41, 46]

TOTAL_BARS = 40   # 2 intro + 12 + 12 + 12 + 2 tag
TOTAL = int((TOTAL_BARS * BAR + 4.0) * SR)

# ---------------- arrangement ----------------
def comp_bar(bar, chord, sparse=False):
    voic = sorted(VOIC[chord])
    b0 = bar * BAR
    if sparse:
        stabs = [(0.0, 0.9, 0.9)]
    else:
        stabs = [(0.0, 0.75, 0.95), (1.5, 0.45, 0.7), (3.5, 0.45, 0.75)]
    n = len(voic)
    for (b, d, v) in stabs:
        t = b0 + sw(b) * BEAT
        for i, m in enumerate(voic):
            # voice the chord: top melody note speaks slightly louder than
            # the inner voices so the comping lines cut through
            if n > 1 and i == n - 1:
                v_off = 5
            elif n > 2 and 0 < i < n - 1:
                v_off = -3
            else:
                v_off = 0
            vel = int(v * 100 + v_off + random.randint(-4, 4))
            on(0, m, vel, t, d * BEAT)

def bass_bar(bar, idx):
    R = ROOTS[idx]
    nxt = ROOTS[(idx + 1) % 12]
    third = R + 3 if PROG[idx] in ("Gm7", "F#dim") else R + 4
    appr = nxt - 1
    notes = [R, third, R + 7, appr]
    b0 = bar * BAR
    # walking line with a gentle push on the "2" and "4" (beats 1 and 3)
    accents = [0, 6, -2, 5]
    for i, m in enumerate(notes):
        vel = 96 + accents[i] + random.randint(-5, 5)
        on(1, m, vel, b0 + i * BEAT, 0.85 * BEAT)

def drums_bar(bar, ghost=False, crash=False):
    b0 = bar * BAR
    # swung shuffle ride: ding on 1 and 3, swung offbeats between
    ride = [(0.0, 100), (1.0, 84), (1.5, 88), (2.0, 100), (3.0, 84), (3.5, 92)]
    for (b, v) in ride:
        on(9, 51, v + random.randint(-3, 3), b0 + sw(b) * BEAT, 0.12)
    # pedal-hat "chick" accents on 2 and 4
    on(9, 44, 94 + random.randint(-3, 3), b0 + 1 * BEAT, 0.1)
    on(9, 44, 94 + random.randint(-3, 3), b0 + 3 * BEAT, 0.1)
    # feathered kick on 1 and 3
    on(9, 36, 46, b0, 0.1)
    on(9, 36, 40, b0 + 2 * BEAT, 0.1)
    if ghost:
        on(9, 38, 30, b0 + sw(2.5) * BEAT, 0.08)
    if crash:
        on(9, 49, 100, b0, 0.4)

FILL_A = [(2.0, 70, 0.5), (2.5, 73, 0.5), (3.0, 75, 1.0)]
FILL_B = [(2.0, 68, 0.5), (2.5, 70, 0.5), (3.0, 73, 0.5), (3.5, 70, 0.5)]
FILL_C = [(0.0, 70, 0.5), (0.5, 73, 0.5), (1.0, 75, 0.5), (1.5, 77, 0.5), (2.0, 80, 1.0), (3.0, 77, 1.0)]

# intro (bars 0-1)
comp_bar(0, "Bb7", sparse=True)
comp_bar(1, "Bb7", sparse=True)
bass_bar(0, 0)
for i, m in enumerate([46, 50, 53, 50]):
    on(1, m, 96, BAR + i * BEAT, 0.85 * BEAT)
drums_bar(0)
drums_bar(1)
for (b, m, d) in [(2.0, 70, 0.5), (2.5, 73, 0.5), (3.0, 75, 0.5), (3.5, 77, 0.5)]:
    on(2, m, 88, bt(1, b), d * BEAT * 0.95)

def vocal_chorus(base):
    for i in range(12):
        bar = base + i
        comp_bar(bar, PROG[i])
        bass_bar(bar, i)
        drums_bar(bar, ghost=(i % 2 == 1), crash=(i == 0))
        if i == 3:
            for (b, m, d) in FILL_A:
                on(2, m, 90, bt(bar, b), d * BEAT * 0.95)
        if i == 7:
            for (b, m, d) in FILL_B:
                on(2, m, 90, bt(bar, b), d * BEAT * 0.95)
        if i == 11:
            for (b, m, d) in FILL_C:
                on(2, m, 92, bt(bar, b), d * BEAT * 0.95)

vocal_chorus(2)
vocal_chorus(14)

# Chorus 3 (bars 26-37): the user's updated lyrics add sung A3 (bars 26-29)
# and B3 (bars 30-33) lines with sax answers; the sax solo closes the chorus
# (bars 34-37). The solo is voiced louder so it actually cuts through.
SOLO = [
    [(0.0,70,0.5),(0.5,73,0.5),(1.0,75,1.0),(2.0,73,0.5),(2.5,70,0.5),(3.0,68,1.0)],
    [(0.0,73,0.5),(0.5,70,0.5),(1.0,68,1.0),(2.0,65,0.5),(2.5,64,0.5),(3.0,63,1.0)],
    [(0.0,70,1.0),(1.0,75,0.5),(1.5,73,0.5),(2.0,70,1.0),(3.0,68,1.0)],
    [(0.0,70,0.5),(0.5,73,0.5),(1.0,75,0.5),(1.5,77,0.5),(2.0,75,1.0),(3.0,73,1.0)],
    [(0.0,74,0.5),(0.5,77,0.5),(1.0,75,1.0),(2.0,74,0.5),(2.5,70,0.5),(3.0,68,1.0)],
    [(0.0,70,0.5),(0.5,68,0.5),(1.0,67,1.0),(2.0,64,0.5),(2.5,62,0.5),(3.0,60,1.0)],
    [(0.0,75,0.5),(0.5,72,0.5),(1.0,69,0.5),(1.5,66,0.5),(2.0,75,1.0),(3.0,72,1.0)],
    [(0.0,70,1.0),(1.0,73,0.5),(1.5,75,0.5),(2.0,77,1.0),(3.0,75,1.0)],
    [(0.0,73,0.5),(0.5,70,0.5),(1.0,68,1.0),(2.0,65,0.5),(2.5,64,0.5),(3.0,63,1.0)],
    [(0.0,65,0.5),(0.5,68,0.5),(1.0,70,1.0),(2.0,73,0.5),(2.5,75,0.5),(3.0,77,1.0)],
    [(0.0,72,0.5),(0.5,75,0.5),(1.0,77,1.0),(2.0,75,0.5),(2.5,72,0.5),(3.0,70,1.0)],
    [(0.0,70,0.5),(0.5,73,0.5),(1.0,75,0.5),(1.5,77,0.5),(2.0,80,0.5),(2.5,82,0.5),(3.0,80,1.0)],
]
for i in range(8):
    # bars 26-33: sung A3/B3 over the rhythm section, sax answers between
    bar = 26 + i
    comp_bar(bar, PROG[i])
    bass_bar(bar, i)
    drums_bar(bar, ghost=(i % 2 == 1), crash=(i == 0))
    if i == 3:      # sax answer before B3
        for (b, m, d) in FILL_A:
            on(2, m, 96, bt(bar, b), d * BEAT * 0.95)
    if i == 7:      # sax answer launching the solo close
        for (b, m, d) in FILL_C:
            on(2, m, 96, bt(bar, b), d * BEAT * 0.95)
for i in range(4):
    # bars 34-37: sax solo close, voiced hot so the solo stands out
    bar = 34 + i
    comp_bar(bar, PROG[8 + i])
    bass_bar(bar, 8 + i)
    drums_bar(bar, ghost=(i % 2 == 0), crash=(i == 0))
    for (b, m, d) in SOLO[8 + i]:
        on(2, m, 104 + random.randint(-4, 4), bt(bar, b), d * BEAT * 0.92)

# tag (bars 38-39)
comp_bar(38, "Bb7")
bass_bar(38, 0)
drums_bar(38)
for (b, m, d) in [(0.0,77,0.5),(0.5,75,0.5),(1.0,73,0.5),(1.5,70,0.5),(2.0,68,1.0)]:
    on(2, m, 90, bt(38, b), d * BEAT * 0.95)
tf = 39 * BAR
for m in VOIC["Bb9"]:
    on(0, m, 100, tf, 3.2)
on(1, 46, 105, tf, 3.2)
on(2, 82, 96, tf, 2.8)
on(9, 49, 105, tf, 0.6)
on(9, 51, 100, tf, 0.4)
on(9, 36, 100, tf, 0.2)

# ---------------- synthesis humanization ----------------
def note_pairs(evs):
    """Pair the canonical (on, off) events, preserving append order."""
    pairs = []
    i = 0
    while i < len(evs):
        t, kind, args = evs[i]
        if kind == "on":
            pairs.append((t, evs[i + 1][0], args[0], args[1], args[2]))
            i += 2
        else:
            i += 1
    return pairs


def synth_stream(ch, seed, sigma_ms, clamp_ms=15.0, expression=False):
    """Build the fluidsynth event stream for one instrument from the canonical
    note data:

    - deterministic Gaussian micro-timing jitter; a note's on and off shift
      together so durations (and the score) are untouched
    - for the sax (expression=True): CC11 swells on sustained notes and subtle
      pitch-bend scoops at phrase starts (bar boundaries or after a rest)

    Nothing here mutates `events` -- extract_notes.py / build_score.py see the
    clean canonical stream."""
    rng = np.random.default_rng(seed)
    pairs = [p for p in note_pairs(events) if p[2] == ch]
    out = []
    prev_off = None
    for (t_on, t_off, c, key, vel) in pairs:
        dur = t_off - t_on
        jit = float(np.clip(rng.normal(0.0, sigma_ms / 1000.0),
                            -clamp_ms / 1000.0, clamp_ms / 1000.0))
        n_on, n_off = t_on + jit, t_off + jit
        dur_beats = dur / BEAT
        beat_pos = t_on / BEAT
        at_bar = abs(beat_pos - round(beat_pos / 4) * 4) < 0.01
        after_rest = prev_off is None or (beat_pos * BEAT - prev_off) >= 1.0 * BEAT
        if expression:
            if at_bar or after_rest:
                # scoop: slide up from -35..-50 cents to pitch over ~60 ms
                cents = -35.0 - float(rng.uniform(0.0, 15.0))
                bend = 8192 + int(round(8192 * (2 ** (cents / 1200) - 1)))
                out.append((n_on, "bend", (c, bend)))
                out.append((n_on + 0.06, "bend", (c, 8192)))
            if dur_beats >= 0.75:
                # expression swell on sustained notes, reset to default after
                out.append((n_on, "cc", (c, 11, 92)))
                out.append((n_on + 0.4 * dur, "cc", (c, 11, 112)))
                out.append((n_on + 0.8 * dur, "cc", (c, 11, 100)))
                out.append((n_off, "cc", (c, 11, 127)))
        out.append((n_on, "on", (c, key, vel)))
        out.append((n_off, "off", (c, key)))
        prev_off = n_off
    return out


# ---------------- render ----------------
def render_to_buffers(synth, evs, total):
    """Render a list of (time, kind, args) events into stereo float buffers."""
    evs = sorted(evs, key=lambda e: e[0])
    Lb = np.zeros(total, dtype=np.float32)
    Rb = np.zeros(total, dtype=np.float32)
    Lc = Lb.ctypes.data_as(POINTER(c_float))
    Rc = Rb.ctypes.data_as(POINTER(c_float))
    pos = 0
    CH = 2048
    ei = 0
    n_ev = len(evs)
    while pos < total:
        while ei < n_ev and evs[ei][0] * SR <= pos + CH:
            ts = int(evs[ei][0] * SR)
            if ts > pos:
                n = ts - pos
                lib.fluid_synth_write_float(synth, n, Lc, pos, 1, Rc, pos, 1)
                pos += n
            kind, args = evs[ei][1], evs[ei][2]
            if kind == "on":
                lib.fluid_synth_noteon(synth, args[0], args[1], args[2])
            elif kind == "off":
                lib.fluid_synth_noteoff(synth, args[0], args[1])
            elif kind == "pc":
                lib.fluid_synth_program_change(synth, args[0], args[1])
            elif kind == "cc":
                lib.fluid_synth_cc(synth, args[0], args[1], args[2])
            elif kind == "bend":
                lib.fluid_synth_pitch_bend(synth, args[0], args[1])
            ei += 1
        n = min(CH, total - pos)
        lib.fluid_synth_write_float(synth, n, Lc, pos, 1, Rc, pos, 1)
        pos += n
    return Lb, Rb


# per-stem synthesis streams (jitter sigma in ms; clamp bounds the extremes)
streams = {
    "piano": synth_stream(0, seed=101, sigma_ms=6.0, clamp_ms=12.0),
    "bass":  synth_stream(1, seed=102, sigma_ms=5.0, clamp_ms=10.0),
    "sax":   synth_stream(2, seed=103, sigma_ms=8.0, clamp_ms=15.0, expression=True),
    "drums": synth_stream(9, seed=104, sigma_ms=6.0, clamp_ms=12.0),
}
synths = {"piano": piano_synth, "bass": bass_synth, "sax": sax_synth, "drums": drums_synth}

print(f"rendering 4 stems ({TOTAL/SR:.1f}s, swing={SWING:.2f}) ...", flush=True)
stems = {}
for name in ["piano", "bass", "sax", "drums"]:
    L, R = render_to_buffers(synths[name], streams[name], TOTAL)
    stems[name] = (L, R)
    print(f"  {name:>6}: {len(streams[name]):4d} synth events", flush=True)
print("synth render done", flush=True)

# ---------------- farty tenor-sax treatment ----------------
def make_farty(x, sr, seed):
    """Gritty, honking, 'farty' tenor sax: heavy saturation for harmonics, a slow
    amplitude wobble for a raunchy honk, and envelope-gated rasp (reed buzz).
    Preserves the instrument's original level so the mix stays balanced."""
    rng = np.random.default_rng(seed)
    in_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-9
    # 1. grit: strong saturation (blown reed / overdriven amp)
    y = np.tanh(x * 5.5) / np.tanh(5.5)
    # 2. honk: slow irregular amplitude wobble
    w = max(1, int(sr / 45))
    mod = np.convolve(rng.uniform(-1, 1, len(y)), np.ones(w) / w, "same")
    mod /= (np.abs(mod).max() + 1e-9)
    y = y * (1.0 + 0.22 * mod)
    # 3. rasp: envelope-following high-passed noise (reed buzz / breath)
    w2 = max(1, int(0.008 * sr))
    env = np.convolve(np.abs(y), np.ones(w2) / w2, "same")
    env /= (env.max() + 1e-9)
    noise = rng.uniform(-1, 1, len(y))
    w3 = max(1, int(0.003 * sr))
    noise = noise - np.convolve(noise, np.ones(w3) / w3, "same")
    y = y + noise * env * 0.10
    # 4. restore the sax's original level
    out_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    y = y * (in_rms / out_rms)
    return y.astype(np.float32)

L_sax, R_sax = stems["sax"]
stems["sax"] = (make_farty(L_sax, SR, seed=13), make_farty(R_sax, SR, seed=29))

# ---------------- write dry stems ----------------
def write_wav(path, L, R):
    peak = max(float(np.abs(L).max()), float(np.abs(R).max()))
    g = 1.0
    if peak > 0.98:
        g = 0.98 / peak
        print(f"  {os.path.basename(path)}: peak {peak:.3f} -> trimmed to {g:.3f}")
    out = np.empty(2 * len(L), dtype=np.int16)
    out[0::2] = np.clip(L * g * 32767, -32768, 32767).astype(np.int16)
    out[1::2] = np.clip(R * g * 32767, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(out.tobytes())
    print(f"wrote {path} (peak {peak:.3f})", flush=True)

for name in ["piano", "bass", "sax", "drums"]:
    write_wav(os.path.join(HERE, f"stem_{name}.wav"), *stems[name])
print("stems done (mix.py combines them into band.wav)", flush=True)