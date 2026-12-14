#!/usr/bin/env python3
"""Render the MusicXML score to a multi-page PDF via headless MuseScore.

MuseScore (run from the extracted squashfs-root, offscreen) is used because
the previous verovio + cairosvg pipeline silently dropped lyric text from the
PDF depending on the render configuration. After rendering, the script
verifies that the lyric syllables from vocal_notes.json are present in the
PDF text and exports a page-1 PNG preview via pdftoppm.

Outputs:
  jazz_song/brown_sheen_shuffle.pdf
  jazz_song/score_p1.png
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "brown_sheen_shuffle.musicxml")
out = os.path.join(HERE, "brown_sheen_shuffle.pdf")
png = os.path.join(HERE, "score_p1.png")


def find_musescore():
    """Prefer the extracted AppImage root (no FUSE needed); fall back to the AppImage."""
    apprun = os.path.join(HERE, "squashfs-root", "AppRun")
    if os.path.exists(apprun):
        return apprun
    appimage = os.path.join(HERE, "musescore.AppImage")
    if os.path.exists(appimage):
        return appimage
    sys.exit("error: no MuseScore found (squashfs-root/AppRun or musescore.AppImage)")


def render_pdf():
    ms = find_musescore()
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    if os.path.exists(out):
        os.remove(out)
    r = subprocess.run([ms, src, "-o", out], env=env, cwd=HERE,
                       capture_output=True, text=True)
    if not os.path.exists(out) or os.path.getsize(out) == 0:
        sys.exit(f"error: MuseScore PDF export failed (rc={r.returncode})\n"
                 f"{r.stderr[-500:]}")
    print(f"rendered {out} ({os.path.getsize(out)} bytes)")


def verify_lyrics():
    """Check every vocal syllable appears, in order, in the PDF text."""
    r = subprocess.run(["pdftotext", "-layout", out, "-"],
                       capture_output=True, text=True)
    flat = re.sub(r"\s+", "", r.stdout)
    # normalize common ligatures pdftotext may emit (fi, fl, ff)
    flat = flat.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\ufb04", "ff")
    vocal = json.load(open(os.path.join(HERE, "vocal_notes.json")))
    keys = ["A1", "A1p", "B1", "A2", "A2p", "B2", "A3", "B3"]
    pos, missing = 0, []
    for k in keys:
        for s in vocal[k]["syllables"]:
            needle = re.sub(r"\s+", "", s)
            idx = flat.find(needle, pos)
            if idx < 0:
                missing.append(f"{k}:{s}")
            else:
                pos = idx + len(needle)
    if missing:
        sys.exit(f"error: missing lyrics in PDF: {missing}")
    total = sum(len(vocal[k]["syllables"]) for k in keys)
    print(f"verified: all {total} lyric syllables present in order")


def preview_png():
    subprocess.run(["pdftoppm", "-png", "-f", "1", "-l", "1", "-r", "100",
                    out, os.path.join(HERE, "score_p1_tmp")], check=True)
    tmp = os.path.join(HERE, "score_p1_tmp-1.png")
    if os.path.exists(tmp):
        os.replace(tmp, png)
        print(f"wrote {png} ({os.path.getsize(png)} bytes)")


if __name__ == "__main__":
    render_pdf()
    verify_lyrics()
    preview_png()