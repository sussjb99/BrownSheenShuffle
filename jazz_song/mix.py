#!/usr/bin/env python3
"""Combine the four dry band stems into band.wav -- stereo placement (bass and
kick dead-center, piano slightly left, tenor sax slightly right), gentle
high-pass on piano/sax so they don't muddy the upright bass, one shared
small-club room reverb across the band bus, and light bus compression -- then
mix band + vocal, write final WAVs, and encode MP3s with metadata.

The band bus preserves the previous band.wav's level (peak-normalized to the
same -1 dBFS) and length (100.0 s, events starting at t=0), so vocal
placement stays in sync.
"""
import math, os, shutil, subprocess, wave
import numpy as np

FFMPEG = shutil.which("ffmpeg") or "/home/susserj/.local/bin/ffmpeg"
SR = 44100
HERE = os.path.dirname(os.path.abspath(__file__))

def load_wav(path):
    with wave.open(path, "rb") as w:
        n = w.getnframes(); ch = w.getnchannels(); sr = w.getframerate()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    assert sr == SR, f"{path}: sr={sr}"
    if ch == 1:
        return np.column_stack([data, data])
    return data.reshape(-1, ch)

def write_wav(path, L, R):
    out = np.empty(2 * len(L), dtype=np.int16)
    out[0::2] = np.clip(L * 32767, -32768, 32767).astype(np.int16)
    out[1::2] = np.clip(R * 32767, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(out.tobytes())

# ---------------- band bus ----------------
def highpass(x, fc=95.0, order=2):
    """Gentle Butterworth-magnitude high-pass (FFT-based, deterministic).
    H(f) = 1/sqrt(1 + (fc/f)^(2*order))  -> passes frequencies ABOVE fc,
    attenuates below (removes low-end rumble/mud from piano & sax)."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    with np.errstate(divide="ignore"):
        H = 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-9)) ** (2 * order))
    H[0] = 0.0
    return np.fft.irfft(X * H, n).astype(np.float32)

def pan_mono(mono, p):
    """Constant-power pan of a mono signal; p in [-1, 1] (-1 left, +1 right)."""
    gL = math.sqrt((1.0 - p) / 2.0)
    gR = math.sqrt((1.0 + p) / 2.0)
    return mono * gL, mono * gR

def bus_compress(x, thr=0.25, ratio=2.0, block_s=0.02, smooth_s=0.06):
    """Light deterministic block-peak compressor (same gain both channels)."""
    n = len(x)
    b = int(block_s * SR)
    nb = n // b
    xb = x[:nb * b].reshape(nb, b, 2)
    pk = np.abs(xb).max(axis=(1, 2))
    g = np.ones(nb)
    over = pk > thr
    g[over] = (thr / pk[over]) ** (1.0 - 1.0 / ratio)
    k = max(1, int(smooth_s / block_s))
    half = k // 2
    gp = np.concatenate([np.repeat(g[:1], half), g,
                         np.repeat(g[-1:], k - 1 - half)])
    gs = np.convolve(gp, np.ones(k) / k, mode="valid")
    y = x.copy()
    y[:nb * b] = (xb * gs[:, None, None]).reshape(nb * b, 2)
    return y

def add_room(x, wet, seed):
    """Shared multi-tap small-club room (same algorithm as the original band)."""
    r = np.random.default_rng(seed)
    y = x.copy()
    n_taps = 56
    for i in range(n_taps):
        frac = i / n_taps
        d = int((0.018 + 1.35 * frac ** 0.85) * SR) + int(r.integers(-40, 40))
        if d <= 0 or d >= len(x):
            continue
        g = wet * math.exp(-frac * 2.4) * r.uniform(0.55, 1.0)
        y[d:] += x[:-d] * g
    return y


def make_fart(duration=1.5, seed=99):
    """Fallback only: a synthesized cartoonish rip-fart used when the realistic
    recording (fart_realistic.wav) is missing. A low pulse carrier (~58 -> 34 Hz)
    amplitude-modulated at a wobbling ~11 Hz rip rate, an onset noise spray, and
    a floppy low-pass. Deterministic; normalized to peak 1.0."""
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    t = np.arange(n) / SR
    # rip rate wobbles between ~8.5 and 13.5 Hz
    rip = 11.0 + 2.5 * np.sin(2 * np.pi * 0.8 * t + 1.0)
    phase = np.cumsum(rip) / SR
    p = phase % 1.0
    pulse = (1.0 - np.exp(-90.0 * p)) * np.exp(-7.0 * p)   # snap + decay per pulse
    # descending carrier pitch
    f0 = 58.0 - 24.0 * (t / duration)
    cph = np.cumsum(f0) / SR
    saw = 2.0 * (cph % 1.0) - 1.0
    saw += 0.35 * (2.0 * ((2.0 * cph) % 1.0) - 1.0)         # 2nd-harmonic rasp
    y = saw * pulse
    # onset spray: low-passed noise burst over the first third
    noise = rng.uniform(-1.0, 1.0, n)
    w = max(1, int(SR / 250))
    noise = np.convolve(noise, np.ones(w) / w, "same")
    y += noise * np.clip(1.0 - t / (0.33 * duration), 0.0, 1.0) * 0.6
    # envelope: 60 ms swell, decay over the last third
    env = np.ones(n)
    a = int(0.06 * SR)
    env[:a] = np.linspace(0.0, 1.0, a)
    d = int(0.35 * SR)
    env[-d:] *= np.linspace(1.0, 0.0, d)
    y *= env
    # floppy low-pass ~260 Hz (FFT Butterworth-magnitude, like the high-pass)
    X = np.fft.rfft(y)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    H = 1.0 / np.sqrt(1.0 + (f / 260.0) ** 4)
    H[0] = 0.0
    y = np.fft.irfft(X * H, n)
    peak = float(np.abs(y).max()) + 1e-9
    return (y / peak).astype(np.float32)

stem_names = ["piano", "bass", "sax", "drums"]
stems = {name: load_wav(os.path.join(HERE, f"stem_{name}.wav")) for name in stem_names}
n = min(len(v) for v in stems.values())
stems = {k: v[:n] for k, v in stems.items()}
print(f"stems loaded: {n/SR:.3f}s each")

# stereo placement: piano ~22% left, sax ~22% right, bass dead-center,
# drums keep their rendered stereo width (kick sits center in the kit).
# The tenor sax gets a +6 dB bus boost so it reads as the lead voice over the
# rhythm section (it was sitting under the band during its own solo chorus).
piano_m = highpass(stems["piano"].mean(axis=1), fc=95.0)
sax_m = highpass(stems["sax"].mean(axis=1), fc=95.0) * 2.0
bass_m = stems["bass"].mean(axis=1)          # upright bass: mono, dead-center
pL, pR = pan_mono(piano_m, -0.45)
sL, sR = pan_mono(sax_m, +0.45)
drums = stems["drums"]

busL = pL + sL + bass_m + drums[:, 0]
busR = pR + sR + bass_m + drums[:, 1]

# light bus compression for glue (joint stereo bus, same gain both channels;
# threshold kept high so the boosted sax solo's dynamic lift is not squashed),
# then one shared room for the whole band
bus = bus_compress(np.column_stack([busL, busR]), thr=0.45, ratio=2.0)
busL, busR = bus[:, 0], bus[:, 1]

busL = add_room(busL, 0.16, 21)
busR = add_room(busR, 0.16, 22)

# fade out last 0.4s (matches the original band.wav tail)
fade = int(0.4 * SR)
busL[-fade:] *= np.linspace(1, 0, fade)
busR[-fade:] *= np.linspace(1, 0, fade)

# normalize to -1 dBFS -- same target as the original band.wav, so the
# established vocal:band balance in the final mix is preserved
peak = max(float(np.abs(busL).max()), float(np.abs(busR).max()))
g = 0.891 / peak if peak > 0 else 1.0
busL *= g; busR *= g
print(f"band bus peak {peak:.3f} -> gain {g:.3f}")

# the big rip-fart that closes the song (the lyrics' "BBBB...ZZZZ...UUUU"),
# placed right after the final Bb9 has decayed (~96.8 s). Prefer the realistic
# recording (fart_realistic.wav — a trimmed/normalized CC BY-SA capture); fall
# back to the synthesized cartoon rip if the asset is missing.
fart_path = os.path.join(HERE, "fart_realistic.wav")
if os.path.exists(fart_path):
    with wave.open(fart_path, "rb") as wf:
        fart = np.frombuffer(wf.readframes(wf.getnframes()),
                             dtype=np.int16).astype(np.float32) / 32768.0
    src = "realistic recording"
else:
    fart = make_fart(duration=1.2, seed=99)
    src = "synthesized fallback"
fart = fart * (0.8 / (float(np.abs(fart).max()) + 1e-9))   # big, but under the band peak
f0 = int(96.8 * SR)
f1 = min(f0 + len(fart), len(busL))
busL[f0:f1] += fart[:f1 - f0]
busR[f0:f1] += fart[:f1 - f0]
print(f"fart SFX ({src}) placed at 96.8 s ({len(fart)/SR:.2f}s, peak 0.8)")

band_path = os.path.join(HERE, "band.wav")
write_wav(band_path, busL, busR)
nz = np.where(np.abs(np.column_stack([busL, busR])).max(axis=1) > 1e-4)[0]
print(f"wrote band.wav: {len(busL)/SR:.3f}s, first sound at {nz[0]/SR*1000:.1f} ms")

# ---------------- band + vocal mix ----------------
band = load_wav(band_path)
voc = load_wav(os.path.join(HERE, "vocal_omnivoice.wav"))
n = min(len(band), len(voc))
band, voc = band[:n], voc[:n]

# diagnostics: RMS of vocal in singing windows vs silence
vrms = np.sqrt((voc.mean(axis=1) ** 2).mean())
print(f"band len {len(band)/SR:.1f}s  vocal len {len(voc)/SR:.1f}s  vocal RMS {vrms:.4f}")
# check vocal has syllable structure (variance of short-window RMS)
win = int(0.1 * SR)
m = voc.mean(axis=1)
wins = [np.sqrt((m[i:i+win]**2).mean()) for i in range(0, len(m)-win, win)]
nz = [w for w in wins if w > 0.02]
print(f"vocal active windows: {len(nz)}/{len(wins)}")

# mix: vocals on top, gentle glue compression, normalize.
# The high-pass bug fix restored the piano & sax (they had been crushed by an
# inverted filter acting as a low-pass), so the band is now a full quartet+vox
# bus. band_gain is set to keep the established vocal lift (~4 dB voice over
# band, measured on the singing sections).
vocal_gain = 1.6
band_gain = 0.90
mix = band * band_gain + voc * vocal_gain
# soft-knee saturation for glue (vocals sit on top, gently compressed)
mix = np.tanh(mix * 1.3) / np.tanh(1.3)
peak = max(np.abs(mix[:, 0]).max(), np.abs(mix[:, 1]).max())
mix *= 0.95 / peak
print(f"mix peak {peak:.3f} -> normalized")

out = np.clip(mix * 32767, -32768, 32767).astype(np.int16)
with wave.open(os.path.join(HERE, "final.wav"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(out.tobytes())

# instrumental (band only, same normalization approach)
inst = band.copy()
ipeak = max(np.abs(inst[:, 0]).max(), np.abs(inst[:, 1]).max())
inst *= 0.95 / ipeak
iout = np.clip(inst * 32767, -32768, 32767).astype(np.int16)
with wave.open(os.path.join(HERE, "instrumental.wav"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(iout.tobytes())
print("wrote final.wav + instrumental.wav")

LYRICS = open(os.path.join(HERE, "lyrics.txt")).read()
common = [
    "-metadata", "title=Brown Sheen Shuffle",
    "-metadata", "artist=The Brown Sheen Quintet",
    "-metadata", "composer=sussjb99",
    "-metadata", "album=Jazz Blues Sessions",
    "-metadata", "genre=Jazz",
    "-metadata", "date=2026",
    "-metadata", "comment=Original lyrics in classic 12-bar blues form; male raspy neural singing voice (omnivoice-singing) vocal; fluidsynth band",
]
cmd = [FFMPEG, "-y", "-i", os.path.join(HERE, "final.wav"),
       "-codec:a", "libmp3lame", "-b:a", "192k",
       "-metadata", f"lyrics={LYRICS}"] + common + [os.path.join(HERE, "brown_sheen_shuffle.mp3")]
r = subprocess.run(cmd, capture_output=True, text=True)
print("mp3 rc:", r.returncode)
if r.returncode != 0:
    print(r.stderr[-800:])

cmd2 = [FFMPEG, "-y", "-i", os.path.join(HERE, "instrumental.wav"),
        "-codec:a", "libmp3lame", "-b:a", "192k"] + common + \
       ["-metadata", "comment=Instrumental version", os.path.join(HERE, "brown_sheen_shuffle_instrumental.mp3")]
r2 = subprocess.run(cmd2, capture_output=True, text=True)
print("inst mp3 rc:", r2.returncode)
if r2.returncode != 0:
    print(r2.stderr[-800:])