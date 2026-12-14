#!/usr/bin/env python3
"""Transcribe the six sung phrases (vocal_omnivoice/*.wav) into note events
using Praat's pitch tracker, quantize onto the song's grid, and align one
syllable of lyric per note.

Pipeline per phrase:
  1. trim silence (same rule as place_omnivoice_vocal.py)
  2. Praat pitch -> voiced f0 contour (median-smoothed, octave-glitch fixed)
  3. segment into notes (pitch runs separated by consonant gaps)
  4. quantize onsets/durations to a 1/16-beat grid; merge grid collisions
  5. split/merge notes so there is exactly one note per lyric syllable
  6. cap durations so notes never overlap the next onset

Phrases are placed at the bars used by place_omnivoice_vocal.py:
  A1@2, A1p@6, B1@10, A2@14, A2p@18, B2@22, A3@26, B3@30
  (phrase onset = bar downbeat)

Output: jazz_song/vocal_notes.json
"""
import json
import os
import numpy as np
import parselmouth as pm
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BEAT = 0.6
BAR = 4 * BEAT
GRID = 0.25                      # 1/16 beat (sixteenth) quantization grid
PLACEMENTS = {"A1": 2, "A1p": 6, "B1": 10, "A2": 14, "A2p": 18, "B2": 22,
              "A3": 26, "B3": 30}

# Kept identical to LINES in render_vocal_omnivoice.py (syllable alignment).
# The "BBBB...ZZZ...UUU" line in lyrics.txt is the end-of-song fart SFX
# (mix.py), not a sung phrase, so it is not here.
LYRICS = {
    "A1":  "My ass is making noises I don't know what to do",
    "A1p": "It's making quite a ruckus, it could happen to you",
    "B1":  "I'm gonna find a corner and let it all come out",
    "A2":  "My baby left me with her face looking kinda green",
    "A2p": "I said to my baby, I hope my pants don't show a brownn sheen",
    "B2":  "Baby I Gonna drop the trumpet and just let it all out",
    "A3":  "If I'd a known before what my ass was going to do",
    "B3":  "I would have planned much better and tried to find the location of the lou",
}

NOTE_NAMES = {0: 'C', 1: 'C#', 2: 'D', 3: 'D#', 4: 'E', 5: 'F',
              6: 'F#', 7: 'G', 8: 'G#', 9: 'A', 10: 'A#', 11: 'B'}


def midi_name(m):
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def trim(a, sr):
    """Same leading/trailing silence trim as place_omnivoice_vocal.py."""
    win = int(0.02 * sr)
    nwin = len(a) // win
    rms = np.array([np.sqrt(np.mean(a[i*win:(i+1)*win]**2)) for i in range(nwin)])
    rmax = float(rms.max()) + 1e-9
    idx = np.where(rms > 0.12 * rmax)[0]
    s = int(idx[0]) * win if len(idx) else 0
    e = int((idx[-1] + 1) * win) if len(idx) else len(a)
    return a[s:e], s / sr


def median_smooth(x, valid, k=5):
    out = x.copy()
    h = k // 2
    for i in range(len(x)):
        lo, hi = max(0, i - h), min(len(x), i + h + 1)
        vals = x[lo:hi][valid[lo:hi]]
        if len(vals):
            out[i] = np.median(vals)
    return out


def pitch_contour(key):
    """Return (times, midi_or_nan, env) for a phrase, trimmed like placement."""
    path = os.path.join(HERE, "vocal_omnivoice", f"{key}.wav")
    a, sr = sf.read(path)
    a = np.asarray(a, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=-1)
    a, _ = trim(a, sr)
    snd = pm.Sound(a.astype(np.float64), float(sr))
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=400)
    f0 = pitch.selected_array["frequency"].copy()
    times = pitch.xs()
    win = max(1, int(0.01 * sr))
    env = np.array([np.sqrt(np.mean(a[int(t*sr):int(t*sr)+win]**2)) for t in times])
    voiced = (f0 > 0) & (env > 0.02)
    f0s = median_smooth(f0, voiced, k=5)
    midi = np.where(voiced, 69 + 12 * np.log2(np.maximum(f0s, 1e-6) / 440), np.nan)
    return times, midi, env, voiced


def segment_notes(times, midi, env, voiced):
    """Group voiced frames into chunks (consonant gaps), then pitch runs."""
    chunks = []
    i, n = 0, len(voiced)
    while i < n:
        if voiced[i]:
            j, gap = i, 0
            while j + 1 < n:
                if voiced[j + 1]:
                    j, gap = j + 1, 0
                else:
                    gap += 1
                    if gap >= 4:            # >= 40 ms unvoiced gap ends a chunk
                        break
                    j += 1
            chunks.append((i, j))
            i = j + 1
        else:
            i += 1

    notes = []
    for (s, e) in chunks:
        if e - s < 3:
            continue
        seg_m = np.round(midi[s:e+1])
        seg_t = times[s:e+1]
        seg_e = env[s:e+1]
        pos = seg_e[seg_e > 0.02]
        med_e = float(np.median(pos)) if len(pos) else float(np.median(seg_e))
        # split the chunk at energy dips (consonant/syllable boundaries) even
        # when the pitch stays constant, so quick syllables are not merged
        split_at = [0]
        k = 2
        while k < len(seg_e) - 2:
            if (seg_e[k] < 0.55 * med_e and seg_e[k] <= seg_e[k-1]
                    and seg_e[k] <= seg_e[k+1]
                    and any(seg_e[j] > 0.75 * med_e
                            for j in range(k + 1, min(k + 5, len(seg_e))))
                    and k - split_at[-1] >= 3):
                split_at.append(k)
            k += 1
        split_at.append(len(seg_e))
        for bi in range(len(split_at) - 1):
            s2, e2 = split_at[bi], split_at[bi+1]
            if e2 - s2 < 2:
                continue
            sub_m = seg_m[s2:e2]
            sub_t = seg_t[s2:e2]
            sub_e = seg_e[s2:e2]
            bounds = [0]
            for kk in range(1, len(sub_m)):
                if sub_m[kk] != sub_m[kk-1]:
                    bounds.append(kk)
            bounds.append(len(sub_m))
            for pj in range(len(bounds) - 1):
                a, b = bounds[pj], bounds[pj+1]
                t0, t1 = sub_t[a], sub_t[min(b, len(sub_t)-1)]
                if t1 - t0 < 0.05:
                    continue
                mv = int(np.round(np.median(sub_m[a:b])))
                notes.append({"t0": float(t0), "t1": float(t1), "midi": mv,
                              "rms": float(np.median(sub_e[a:b]))})
    # merge same-pitch fragments separated by a small (non-zero) gap: Praat
    # sometimes chops one sustained note into pieces with tiny unvoiced holes.
    merged = []
    for nt in notes:
        gap = nt["t0"] - merged[-1]["t1"] if merged else 9
        if merged and 0.005 < gap < 0.06 and nt["midi"] == merged[-1]["midi"]:
            merged[-1]["t1"] = nt["t1"]
        else:
            merged.append(nt)
    return merged


def fix_octave_glitches(notes):
    """Snap notes that jump >7 semitones away from a local pitch reference.
    Uses a sliding-window median so a single glitch does not corrupt its
    well-behaved neighbours (two-pass: flag first, then snap)."""
    midis = [n["midi"] for n in notes]
    m = len(midis)
    if m < 3:
        return notes
    W = 3
    outlier = [False] * m
    for i in range(m):
        lo, hi = max(0, i - W), min(m, i + W + 1)
        ref = [midis[j] for j in range(lo, hi) if j != i]
        if ref and abs(midis[i] - np.median(ref)) > 7:
            outlier[i] = True
    for i in range(m):
        if outlier[i]:
            lo, hi = max(0, i - W), min(m, i + W + 1)
            ref = [midis[j] for j in range(lo, hi) if j != i and not outlier[j]]
            if ref:
                notes[i]["midi"] = int(round(np.median(ref)))
    return notes


def syllables_of(word):
    w = word.lower().strip(".,!?;:'\"")
    vowels = "aeiouy"
    groups, prev_v = 0, False
    for ch in w:
        is_v = ch in vowels
        if is_v and not prev_v:
            groups += 1
        prev_v = is_v
    if w.endswith("e") and groups > 1 and len(w) >= 2 and w[-2] not in vowels:
        groups -= 1
    return max(1, groups)


def lyric_syllables(line):
    """Flatten a lyric line into its syllable sequence (word-level chunks)."""
    out = []
    for word in line.split():
        n = syllables_of(word)
        if n <= 1:
            out.append(word)
        else:
            base = len(word) // n
            pos = 0
            for i in range(n):
                size = base + (1 if i < len(word) % n else 0)
                out.append(word[pos:pos+size])
                pos += size
    return out


def quantize(phrase_notes, bar0):
    """Quantize note times onto the sixteenth grid; merge collisions."""
    q = []
    for nt in phrase_notes:
        b_abs = (nt["t0"] + bar0 * BAR) / BEAT
        b_q = round(b_abs / GRID) * GRID
        dur_q = max(GRID, round((nt["t1"] - nt["t0"]) / BEAT / GRID) * GRID)
        bar = int(b_q // 4)
        beat = b_q - bar * 4
        q.append({"bar": bar, "beat": beat, "dur": dur_q, "midi": nt["midi"]})
    q.sort(key=lambda n: (n["bar"], n["beat"]))
    merged = []
    for n in q:
        if merged and merged[-1]["bar"] == n["bar"] and abs(merged[-1]["beat"] - n["beat"]) < 1e-9:
            if n["dur"] > merged[-1]["dur"]:
                merged[-1]["midi"] = n["midi"]
            merged[-1]["dur"] = max(merged[-1]["dur"], n["dur"])
        else:
            merged.append(dict(n))
    return merged


def align_to_syllables(notes, n_syl):
    """Split/merge grid notes so count == syllable count."""
    notes = [dict(n) for n in notes]
    while len(notes) < n_syl:
        idx = max(range(len(notes)), key=lambda i: notes[i]["dur"])
        n = notes[idx]
        if n["dur"] <= GRID:
            break                                   # cannot split further
        d1 = n["dur"] - 0.5 if n["dur"] >= 1.0 else GRID
        d2 = n["dur"] - d1
        n["dur"] = d1
        b2 = n["beat"] + d1
        bar2 = n["bar"] + int(b2 // 4)
        beat2 = b2 - int(b2 // 4) * 4
        notes.insert(idx + 1, {"bar": bar2, "beat": beat2, "dur": d2, "midi": n["midi"]})
        notes.sort(key=lambda x: (x["bar"], x["beat"]))
    while len(notes) > n_syl:
        idx = min(range(len(notes)), key=lambda i: notes[i]["dur"])
        n = notes[idx]
        cands = [j for j in (idx - 1, idx + 1) if 0 <= j < len(notes)]
        j = max(cands, key=lambda k: notes[k]["dur"])
        m = notes[j]
        keep, gone = (m, n) if m["dur"] >= n["dur"] else (n, m)
        new_dur = keep["dur"] + gone["dur"]
        notes = [x for k, x in enumerate(notes) if k not in (idx, j)]
        notes.append({"bar": keep["bar"], "beat": keep["beat"],
                      "dur": new_dur, "midi": keep["midi"]})
        notes.sort(key=lambda x: (x["bar"], x["beat"]))
    return notes


def cap_durations(notes):
    """Ensure a note never overlaps the next onset (split across bars too)."""
    for i in range(len(notes) - 1):
        n, nx = notes[i], notes[i + 1]
        end = n["beat"] + n["dur"]
        # next onset in absolute beats
        abs_end = n["bar"] * 4 + end
        abs_next = nx["bar"] * 4 + nx["beat"]
        if abs_end > abs_next:
            n["dur"] = abs_next - (n["bar"] * 4 + n["beat"])
    return notes


def transcribe(key):
    bar0 = PLACEMENTS[key]
    times, midi, env, voiced = pitch_contour(key)
    notes = segment_notes(times, midi, env, voiced)
    notes = fix_octave_glitches(notes)
    syls = lyric_syllables(LYRICS[key])
    q = quantize(notes, bar0)
    q = align_to_syllables(q, len(syls))
    q = cap_durations(q)
    for nt, syl in zip(q, syls):
        nt["syllable"] = syl
    return {"key": key, "bar": bar0, "lyrics": LYRICS[key],
            "syllables": syls, "notes": q}


if __name__ == "__main__":
    result = {}
    for key in PLACEMENTS:
        ph = transcribe(key)
        result[key] = ph
        print(f"\n=== {key}  bar {ph['bar']}  notes {len(ph['notes'])}  "
              f"syllables {len(ph['syllables'])}")
        for nt in ph["notes"]:
            print(f"   bar {nt['bar']:>2} beat {nt['beat']:>5.2f}  dur {nt['dur']:>4.2f}  "
                  f"{midi_name(nt['midi']):<4} (midi {nt['midi']})  '{nt['syllable']}'")
    with open(os.path.join(HERE, "vocal_notes.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("\nwrote vocal_notes.json")