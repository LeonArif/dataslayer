"""Writes poppins_metrics.json: advance width of each character in Poppins Regular and Bold, in em.

build_deck.js uses it to count how many lines a text wraps to, so numbered lists get even spacing.
"""
import json
from pathlib import Path
from fontTools.ttLib import TTFont

FONT_DIR = Path.home() / "AppData/Local/Microsoft/Windows/Fonts"
CHARS = [chr(c) for c in range(32, 0x250)] + list("–—‘’“”•·×±≈≤≥→←↑↓…€√∑")
out = {}
for style in ("Regular", "Bold"):
    font = TTFont(FONT_DIR / f"Poppins-{style}.ttf")
    upm = font["head"].unitsPerEm
    cmap, hmtx = font.getBestCmap(), font["hmtx"]
    widths = {ch: round(hmtx[cmap[ord(ch)]][0] / upm, 4) for ch in CHARS if ord(ch) in cmap}
    out[style.lower()] = widths
Path(__file__).with_name("poppins_metrics.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print({k: len(v) for k, v in out.items()}, "avg a-z regular", round(sum(out["regular"][c] for c in "abcdefghijklmnopqrstuvwxyz") / 26, 3))
