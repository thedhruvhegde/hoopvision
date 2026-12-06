#!/usr/bin/env python3
"""Decorative assets for the 'Grid' deck (cream paper, black ink, basketball orange).

    python presentation/make_grid_assets.py   ->  presentation/figures_paper/{grid_bg,glitch_*,qr_*}.png
"""
import os

import numpy as np
from PIL import Image, ImageDraw

OUT = os.path.join(os.path.dirname(__file__), "figures_paper")
os.makedirs(OUT, exist_ok=True)
PAPER, INK, ORANGE = (0xF0, 0xEB, 0xDE), (0x14, 0x14, 0x14), (0xE8, 0x59, 0x0C)
DPI = 160


def mix(a, b, t):
    return tuple(int(round(x * (1 - t) + y * t)) for x, y in zip(a, b))


def grid_background():
    w, h = int(13.333 * DPI), int(7.5 * DPI)
    im = Image.new("RGB", (w, h), PAPER)
    d = ImageDraw.Draw(im)
    step = DPI // 4                       # 0.25 in graph-paper cells
    line = mix(PAPER, INK, 0.085)
    for x in range(0, w, step):
        d.line([(x, 0), (x, h)], fill=line, width=1)
    for y in range(0, h, step):
        d.line([(0, y), (w, y)], fill=line, width=1)
    im.save(os.path.join(OUT, "grid_bg.png"))


def glitch(name, color, w_in, h_in, offsets, pitch=7, lw=2):
    """Stair-stepped column of vertical scanlines on paper; transparent elsewhere."""
    w, h = int(w_in * DPI), int(h_in * DPI)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    n = len(offsets)
    edges = np.linspace(0, h, n + 1).astype(int)
    for (y0, y1), off in zip(zip(edges[:-1], edges[1:]), offsets):
        x0 = int(off * w)
        d.rectangle([x0, y0, w, y1 - 1], fill=PAPER + (255,))
        for x in range(x0 + 2, w, pitch):
            d.rectangle([x, y0, x + lw - 1, y1 - 1], fill=color + (255,))
    im.save(os.path.join(OUT, name))


def qr(name, seed, n_orange):
    rng = np.random.default_rng(seed)
    cells = rng.random((8, 8)) < 0.5
    for r, c in ((0, 0), (0, 7), (7, 0)):      # finder-like corners
        cells[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = True
    on = np.argwhere(cells)
    orange = {tuple(on[i]) for i in rng.choice(len(on), n_orange, replace=False)}
    cell, gap, pad = 22, 3, 8
    side = 8 * cell + 7 * gap + 2 * pad
    im = Image.new("RGB", (side, side), PAPER)
    d = ImageDraw.Draw(im)
    for r in range(8):
        for c in range(8):
            if cells[r, c]:
                x, y = pad + c * (cell + gap), pad + r * (cell + gap)
                d.rectangle([x, y, x + cell - 1, y + cell - 1], fill=ORANGE if (r, c) in orange else INK)
    im.save(os.path.join(OUT, name))


if __name__ == "__main__":
    grid_background()
    glitch("glitch_orange.png", ORANGE, 0.95, 6.5, [0.55, 0.30, 0.42, 0.08, 0.22, 0.0, 0.35, 0.15, 0.5])
    glitch("glitch_ink.png", INK, 0.95, 6.5, [0.0, 0.35, 0.15, 0.5, 0.25, 0.6, 0.4])
    glitch("glitch_ink_small.png", INK, 0.7, 4.6, [0.3, 0.0, 0.45, 0.2, 0.55])
    qr("qr_a.png", 7, 5)
    qr("qr_b.png", 11, 3)
    print("assets written to", OUT)
