#!/usr/bin/env python3
"""Render the song's vocals: MALE voice + Chinese accent (voice design) + very
raspy post-process.

Eight distinct sung lines (choruses 1-2 each get a real A, A', B; chorus 3 adds
the sung A3/B3). Lines are lengthened via the model's `duration` knob so the
vocal reads as continuous rather than sparse. The clean male take is saved to
vocal_omnivoice_cleanmale/<KEY>.wav (backup, so the rasp can be re-tuned without
re-rendering); the raspy take to vocal_omnivoice/<KEY>.wav (used by the
placement/mix). CPU, float32.

Usage: render_vocal_omnivoice.py [KEY ...]  — render only the named phrase(s)
(e.g. `A1p`); with no args, renders every line in LINES."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# The system HF cache is read-only on this box; keep every cache write local.
os.environ.setdefault("HF_HOME", os.path.join(HERE, "hf_cache"))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(HERE, "hf_cache"))

import time
import numpy as np
import torch
import soundfile as sf

OUT = os.path.join(HERE, "vocal_omnivoice")                 # raspy (final)
CLEAN = os.path.join(HERE, "vocal_omnivoice_cleanmale")     # clean male (backup)
os.makedirs(OUT, exist_ok=True)
os.makedirs(CLEAN, exist_ok=True)
MODEL_DIR = os.path.normpath(os.path.join(HERE, "..", "voice", "omnivoice-singing"))

# Eight distinct sung lines. Each chorus uses three DISTINCT lines (A, a real
# A' variation, B); chorus 3 adds the sung A3/B3 lines from the user's updated
# lyrics, with the sax closing the chorus. The "BBBB...ZZZ...UUU" line in
# lyrics.txt is the end-of-song fart SFX (synthesized in mix.py), not a phrase.
#
# Kept in sync with jazz_song/lyrics.txt. "I'm a gona" -> "I'm gonna"
# (clear typo); "brownn" kept verbatim (the user's spelling). A1' uses the
# user's updated line "it could happen to you" (rhymes with "to do").
#
# WHY duration (not speed): the model emits a FIXED number of audio frames and
# rushes the words into them. Left to its own pace it sings a 13-syllable line in
# ~2.1s (~0.16 s/syllable) and clips the phrase endings — that was the "words cut
# off at the end" bug. Forcing a per-line duration makes the model genuinely
# STRETCH the delivery to fill the frames (~0.3+ s/syllable), so every word is
# sung. Each line's duration = the model's own natural token estimate / frame_rate
# * DURATION_FACTOR, so longer lines get proportionally more time.
DURATION_FACTOR = 1.4
LINES = {
    "A1":  "My ass is making noises I don't know what to do",
    "A1p": "It's making quite a ruckus, it could happen to you",
    "B1":  "I'm gonna find a corner and let it all come out",
    "A2":  "My baby left me with her face looking kinda green",
    "A2p": "I said to my baby, I hope my pants don't show a brownn sheen",
    "B2":  "Baby I Gonna drop the trumpet and just let it all out",
    "A3":  "If I'd a known before what my ass was going to do",
    "B3":  "I would have planned much better and tried to find the location of the lou",
}


def make_raspy(x, sr, rng):
    """Gritty, hoarse 'very raspy' texture. Pitch-preserving (keeps the male F0):
    drive+soft-clip grit, a fry-style irregular amplitude crackle, envelope-following
    noise for the raspy 'air', and a mild high-frequency bite."""
    y = np.asarray(x, dtype=np.float64)
    # 1. grit: drive + soft clip (tube-ish saturation)
    y = np.tanh(y * 2.6) / np.tanh(2.6)
    # 2. hoarse crackle: irregular amplitude modulation around ~55 Hz
    w = max(1, int(sr / 55))
    k = np.ones(w) / w
    mod = np.convolve(rng.uniform(-1, 1, len(y)), k, mode="same")
    mod /= (np.abs(mod).max() + 1e-9)
    y = y * (1.0 + 0.25 * mod)
    # 3. raspy air: envelope-following high-passed noise
    w2 = max(1, int(0.004 * sr))
    k2 = np.ones(w2) / w2
    env = np.convolve(np.abs(y), k2, mode="same")
    env /= (env.max() + 1e-9)
    noise = rng.uniform(-1, 1, len(y))
    y = y + (noise - np.convolve(noise, k2, mode="same")) * env * 0.09
    # 4. bite: mild high-frequency content
    y = y + np.diff(y, prepend=y[0]) * 0.13
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    return y.astype(np.float32)


def main():
    from omnivoice.models.omnivoice import OmniVoice

    print("loading omnivoice-singing (device=cpu, dtype=float32) ...", flush=True)
    t0 = time.time()
    model = OmniVoice.from_pretrained(MODEL_DIR, device_map="cpu",
                                      dtype=torch.float32)
    sr = int(model.sampling_rate)
    print(f"loaded in {time.time() - t0:.1f}s   sr={sr}", flush=True)

    rng = np.random.default_rng(7)
    frame_rate = int(model.audio_tokenizer.config.frame_rate)
    keys = sys.argv[1:] or list(LINES.keys())
    for key in keys:
        text = LINES[key]
        t1 = time.time()
        full_text = f"[singing] {text}"
        # Model's own natural duration estimate (in audio frames) -> seconds,
        # then stretched by DURATION_FACTOR so no word is rushed/clipped.
        est = model._estimate_target_tokens(full_text, None, None, speed=1.0)
        dur = est / frame_rate * DURATION_FACTOR
        audios = model.generate(text=full_text, language="English",
                                instruct="male, low pitch, Chinese accent",
                                guidance_scale=3.0, duration=dur)
        a = np.asarray(audios[0], dtype=np.float32)
        dt = time.time() - t1
        # clean male take (backup for rasp re-tuning)
        sf.write(os.path.join(CLEAN, f"{key}.wav"), a, sr)
        # raspy take (final)
        r = make_raspy(a, sr, rng)
        sf.write(os.path.join(OUT, f"{key}.wav"), r, sr)
        print(f"  {key}: target={dur:4.2f}s  got={len(a) / sr:5.2f}s  "
              f"rendered in {dt:6.1f}s  (male + raspy)   |   {text}", flush=True)

    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()