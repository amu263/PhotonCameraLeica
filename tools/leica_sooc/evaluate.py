# -*- coding: utf-8 -*-
"""Renders the looks on real frames for visual review: original | classic | vivid."""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leica_looks import apply_look  # noqa: E402
from build_looks import CLASSIC, VIVID  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')


def load(path, edge=620):
    im = Image.open(path).convert('RGB')
    im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def sheet(paths, name):
    cells = []
    for p in paths:
        base = load(p)
        for look in (None, CLASSIC, VIVID):
            cells.append(base if look is None else apply_look(base, look))
    h = max(c.shape[0] for c in cells)
    w = max(c.shape[1] for c in cells)
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    pad = 6
    canvas = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), 0.08, np.float32)
    for i, c in enumerate(cells):
        y = pad + (i // cols) * (h + pad)
        x = pad + (i % cols) * (w + pad)
        canvas[y:y + c.shape[0], x:x + c.shape[1]] = c
    out = os.path.join(OUT, name)
    Image.fromarray((np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out, quality=92)
    print(out)


if __name__ == '__main__':
    sheet(sys.argv[1:], 'review.jpg')
