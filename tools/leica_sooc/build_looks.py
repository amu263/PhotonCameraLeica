# -*- coding: utf-8 -*-
"""Builds the Leica SOOC looks shipped with Photon Camera."""

import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leica_looks import (Look, apply_look, build_grid, report, write_cube,  # noqa: E402
                         write_plut)

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.normpath(os.path.join(HERE, '..', '..', 'app', 'src', 'main', 'assets'))
OUT = os.path.join(ASSETS, 'luts', 'digital')
REPORT_DIR = os.path.join(HERE, 'out')

SIZE = 33

TONE_X = [0.0, 0.012, 0.045, 0.1842, 0.36, 0.56, 0.78, 0.92, 1.0]


def tone(y):
    return (TONE_X, y)


CLASSIC = Look(
    name='leica_classic',
    exposure=0.0,
    tone_points=tone([0.0012, 0.0098, 0.0398, 0.1815, 0.3830, 0.6060, 0.7960, 0.9230, 1.0]),
    saturation=0.88,
    vibrance=0.04,
    bands={
        'red':     (+3.0, 1.04, -0.004),
        'skin':    (+1.0, 0.96, +0.003),
        'yellow':  (-5.0, 0.96, -0.002),
        'green':   (-14.0, 0.88, -0.010),
        'cyan':    (-4.0, 0.94, -0.002),
        'blue':    (-9.0, 0.88, -0.006),
        'purple':  (-6.0, 0.86, -0.004),
        'magenta': (-4.0, 0.88, -0.002),
    },
    hl_desat=0.16,
    shadow_desat=0.10,
    split=(0.0034, 0.0044, 0.0, 0.0),
    skin=0.75,
    noise_guard=0.55,
    mix=1.0,
)

VIVID = Look(
    name='leica_vivid',
    exposure=0.0,
    tone_points=tone([0.0006, 0.0088, 0.0380, 0.1870, 0.3930, 0.6240, 0.8180, 0.9330, 1.0]),
    saturation=1.10,
    vibrance=0.12,
    bands={
        'red':     (+5.0, 1.14, -0.002),
        'skin':    (+0.5, 1.00, +0.005),
        'yellow':  (-4.0, 1.00, +0.001),
        'green':   (-8.0, 1.02, -0.004),
        'cyan':    (-3.0, 1.00, 0.000),
        'blue':    (-6.0, 0.96, -0.002),
        'purple':  (-7.0, 0.84, -0.004),
        'magenta': (-5.0, 0.90, -0.001),
    },
    hl_desat=0.12,
    shadow_desat=0.05,
    split=(0.0008, 0.0010, 0.0, 0.0),
    skin=0.70,
    noise_guard=0.45,
    mix=1.0,
)


def scene(width=760, height=470):
    """A small synthetic frame with the materials a Leica look must respect."""
    rng = np.random.default_rng(7)
    img = np.zeros((height, width, 3), np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    v = yy / (height - 1)

    sky = np.stack([
        0.30 + 0.45 * v, 0.47 + 0.38 * v, 0.74 + 0.16 * v], axis=-1)[0:150]
    img[0:150] = sky
    img[140:150] *= np.linspace(1.0, 0.85, 10)[:, None, None]

    wall = np.array([0.60, 0.565, 0.515], np.float32)
    img[150:330] = wall * (0.92 + 0.16 * rng.random((180, width, 1))).astype(np.float32)

    leaf = np.array([0.16, 0.34, 0.11], np.float32)
    tex = rng.random((150, 200, 1)).astype(np.float32)
    foliage = leaf * (0.55 + 0.9 * tex)
    img[170:320, 0:200] = foliage

    grass = np.array([0.40, 0.55, 0.17], np.float32)
    img[300:330, 200:470] = grass * (0.8 + 0.35 * rng.random((30, 270, 1)))

    skin = np.array([0.82, 0.615, 0.505], np.float32)
    mask = ((xx - 560) / 62.0) ** 2 + ((yy - 235) / 84.0) ** 2 < 1.0
    img[mask] = skin * (0.93 + 0.10 * (1 - (((xx - 560) / 62.0) ** 2 + ((yy - 235) / 84.0) ** 2))[mask][:, None])

    img[196:214, 500:618] = np.array([0.09, 0.10, 0.16], np.float32)   # navy shade

    img[300:400, 470:760] = np.array([0.52, 0.16, 0.11], np.float32) * 0.9
    img[300:400, 470:760, 0] *= (0.9 + 0.2 * rng.random((100, 290)))
    img[330:352, 500:730] = np.array([0.70, 0.10, 0.075], np.float32)  # car red

    ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)
    img[400:432] = np.repeat(ramp[None, :, None], 3, axis=2).repeat(32, axis=0)

    hues = np.linspace(0, 1, width, dtype=np.float32)
    for i, t in enumerate(hues):
        rgb = _hsv(t, 0.72, 0.92)
        img[432:462, i] = rgb
        img[462:470, i] = _hsv(t, 0.35, 0.98)
    return np.clip(img, 0.0, 1.0)


def _hsv(h, s, v):
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


def contact_sheet(looks, path):
    strip = scene()
    graded = [(look.name, apply_look(strip, look)) for look in looks]
    h, w = strip.shape[:2]
    gap = 8
    sheet = np.ones((h * (1 + len(graded)) + gap * (len(graded) + 2), w + 2 * gap, 3), np.float32)
    sheet[gap:gap + h, gap:gap + w] = strip
    for i, (_, g) in enumerate(graded):
        top = gap + (i + 1) * (h + gap)
        sheet[top:top + h, gap:gap + w] = g
    Image.fromarray((sheet * 255 + 0.5).astype(np.uint8)).save(path)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    grid = build_grid(SIZE)
    for look in (CLASSIC, VIVID):
        print('\n== %s ==' % look.name)
        values = apply_look(grid, look)
        report(look, grid, values)
        plut = os.path.join(OUT, look.name + '.plut')
        write_plut(plut, SIZE, values)
        write_cube(os.path.join(REPORT_DIR, look.name + '.cube'), SIZE, grid, values, look.name)
        print('  wrote %s (%d bytes)' % (plut, os.path.getsize(plut)))
    p = contact_sheet([CLASSIC, VIVID], os.path.join(REPORT_DIR, 'contact_sheet.png'))
    print('\ncontact sheet: %s' % p)


if __name__ == '__main__':
    main()
