#!/usr/bin/env python3
"""Assemble the omnivoice-sung lines into a single mono 44.1 kHz vocal track
(vocal_omnivoice.wav) placed over the band timeline, with light room reverb so
the voice sits in the same space as the instruments."""
import os
import wave
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
SR_OUT = 44100
BEAT = 0.6
BAR = 4 * BEAT          # 2.4 s per bar (100 BPM)
SONG_LEN = 100.0        # matches band.wav (the closing rip-fart outro lives here)

# (song bar, line key) -- classic 12-bar call & response phrasing.
# Each chorus uses three DISTINCT lines (A, a real A' variation, B).
# Chorus 3 sings A3/B3 (bars 26-33); the sax solo closes the chorus (34-37).
PLACEMENTS = [
    (2,  "A1"), (6,  "A1p"), (10, "B1"),   # chorus 1
    (14, "A2"), (18, "A2p"), (22, "B2"),   # chorus 2
    (26, "A3"), (30, "B3"),                # chorus 3
]


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x.astype(np.float32)
    try:
        import soxr
        return soxr.resample(x, sr_in, sr_out).astype(np.float32)
    except Exception:
        n = len(x)
        t = np.linspace(0, n - 1, int(round((n - 1) * sr_out / sr_in)) + 1)
        return np.interp(t, np.arange(n), x).astype(np.float32)


def load(key):
    a, sr = sf.read(os.path.join(HERE, "vocal_omnivoice", f"{key}.wav"))
    if np.ndim(a) > 1:
        a = a.mean(axis=-1)
    a = resample(np.asarray(a, dtype=np.float32), sr, SR_OUT)
    # Trim the model's quiet lead-in so the phrase attacks ON the downbeat.
    # Use an ENERGY-based threshold (RMS of 20 ms windows vs. the loudest window).
    # Set at 12% of peak: high enough to skip the breath / room-tone pocket the
    # model leaves before the first word (which sits at ~5-10% of peak -- a 5%
    # threshold catches it and leaves it in, pushing the onset late), yet low
    # enough to still catch the word onset itself (>=16% of peak). Then a short
    # 6 ms fade-in avoids a click at the new start.
    win = int(0.02 * SR_OUT)
    if len(a) > win:
        nwin = len(a) // win
        rms = np.array([np.sqrt(np.mean(a[i * win:(i + 1) * win] ** 2))
                        for i in range(nwin)])
        rmax = float(rms.max()) + 1e-9
        idx = np.where(rms > 0.12 * rmax)[0]
        if len(idx):
            a = a[int(idx[0]) * win:]
    n_fade = int(0.006 * SR_OUT)
    if n_fade > 0 and len(a) > n_fade:
        a[:n_fade] *= np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    # Level every phrase to a common RMS so a thinner accent line (A1 rendered
    # softest with the Chinese-accent take) doesn't drop under the band. The
    # track-wide normalize in main() then preserves this even balance.
    tgt_rms = 0.15
    cur = float(np.sqrt(np.mean(a ** 2))) + 1e-9
    a = a * np.float32(tgt_rms / cur)
    return a


def reverb(x, wet=0.13):
    out = x.copy()
    for ms, g in [(31, 0.5), (57, 0.4), (83, 0.32), (119, 0.24), (163, 0.18)]:
        d = int(ms * SR_OUT / 1000)
        out[d:] += x[:-d] * g * wet
    return out


def main():
    N = int(SONG_LEN * SR_OUT)
    buf = np.zeros(N, dtype=np.float32)
    for bar, key in PLACEMENTS:
        t0 = int(round(bar * BAR * SR_OUT))
        a = load(key)
        t1 = min(t0 + len(a), N)
        if t0 < N:
            buf[t0:t1] += a[:t1 - t0]
        print(f"  bar {bar:>2}  {key}: {len(a)/SR_OUT:5.2f}s of sung audio", flush=True)

    buf = reverb(buf)
    peak = float(np.abs(buf).max())
    out = np.clip(buf / max(peak, 1e-9) * 0.9, -1, 1)
    with wave.open(os.path.join(HERE, "vocal_omnivoice.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR_OUT)
        w.writeframes((out * 32767).astype(np.int16).tobytes())
    print(f"vocal_omnivoice.wav written (peak {peak:.3f}, {SONG_LEN}s @ {SR_OUT} Hz mono)")


if __name__ == "__main__":
    main()