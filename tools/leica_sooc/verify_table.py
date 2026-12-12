# -*- coding: utf-8 -*-
"""How much does the shipped 33^3 table drift from the authored function?"""
import os, struct
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leica_looks import apply_look
from build_looks import CLASSIC, VIVID

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.normpath(os.path.join(HERE, '..', '..', 'app', 'src', 'main', 'assets', 'luts', 'digital'))


def load(name):
    raw = open(os.path.join(ASSETS, name), 'rb').read()
    size = struct.unpack('<i', raw[8:12])[0]
    return size, np.frombuffer(raw[16:], dtype='<u2').astype(np.float32).reshape(-1, 3) / 65535.0


def sample(size, table, rgb):
    """Trilinear lookup exactly as a 3D texture unit would do it."""
    x = np.clip(rgb, 0.0, 1.0) * (size - 1)
    i0 = np.floor(x).astype(np.int32)
    i1 = np.minimum(i0 + 1, size - 1)
    f = (x - i0).astype(np.float32)
    out = np.zeros(rgb.shape, np.float32)
    for dx in (0, 1):
        wx = f[..., 0] if dx else 1 - f[..., 0]
        for dy in (0, 1):
            wy = f[..., 1] if dy else 1 - f[..., 1]
            for dz in (0, 1):
                wz = f[..., 2] if dz else 1 - f[..., 2]
                ix = i1[..., 0] if dx else i0[..., 0]
                iy = i1[..., 1] if dy else i0[..., 1]
                iz = i1[..., 2] if dz else i0[..., 2]
                idx = (iz * size + iy) * size + ix
                out += table[idx] * (wx * wy * wz)[..., None]
    return out


photos = [
    r'C:\Users\AMU\Pictures\Camera Roll\PhotonCamera_20260725_172021.VOL24 TXD HAS FX5  T.jpg',
    r'C:\Users\AMU\Pictures\Camera Roll\PhotonCamera_20260725_173452.VOL24 TXD HAS FX5  T.jpg',
    r'C:\Users\AMU\Pictures\Camera Roll\PhotonCamera_20260725_174131.VOL24 TXD HAS FX5  T.jpg',
]
for name, look in (('leica_classic.plut', CLASSIC), ('leica_vivid.plut', VIVID)):
    size, table = load(name)
    worst = 0.0
    acc = []
    for p in photos:
        im = Image.open(p).convert('RGB')
        im.thumbnail((900, 900), Image.Resampling.LANCZOS)
        base = np.asarray(im, np.float32) / 255.0
        exact = apply_look(base, look)
        grid = sample(size, table, base)
        d = np.abs(grid - exact).max(axis=2) * 255.0
        acc.append(d.mean())
        worst = max(worst, d.max())
    print('%s  size=%d  mean |err| = %.3f / 255   max |err| = %.2f / 255' % (
        name, size, float(np.mean(acc)), worst))
