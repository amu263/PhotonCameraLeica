# -*- coding: utf-8 -*-
"""
Leica SOOC look factory for Photon Camera.

Produces .plut 3D LUTs (16-byte header + size^3 * RGB uint16, index ((b*S+g)*S+r)*3)
that Photon Camera loads as built-in looks, plus a .cube for reference.

The develop chain follows the order documented by Jiangtherapee-to-Leica (JTL):
  exposure -> highlight shoulder -> brightness -> contrast about 18.42% mid grey
  -> saturation / vibrance -> master tone curve -> per-channel curves
  -> colour model

JTL's gallery-trained network weights are not in its public repository
(assets/**/*.onnx is gitignored), so the semantic relight stage cannot be copied.
What is reproducible is the documented develop maths plus Leica colour science;
that is what this tool implements, in linear light, per pixel, pointwise.
"""
import json
import math
import os
import struct

import numpy as np

# ---------------------------------------------------------------- colour space

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def srgb_decode(v):
    v = np.asarray(v, np.float32)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_encode(v):
    v = np.clip(np.asarray(v, np.float32), 0.0, None)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def linear_to_oklab(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    return np.stack([
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ], axis=-1)


def oklab_to_linear(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return np.stack([
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ], axis=-1)


# ------------------------------------------------------------ monotone pchip

def pchip(xs, ys):
    """Monotone cubic (Fritsch-Carlson) evaluator over a fixed knot set."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    n = xs.size
    h = np.diff(xs)
    delta = np.diff(ys) / h
    m = np.zeros(n)
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    m[0] = delta[0]
    m[-1] = delta[-1]

    def evaluate(x):
        x = np.clip(np.asarray(x, np.float64), xs[0], xs[-1])
        i = np.clip(np.searchsorted(xs, x, side='right') - 1, 0, n - 2)
        t = (x - xs[i]) / h[i]
        t2, t3 = t * t, t * t * t
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        return h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]

    return evaluate


# ---------------------------------------------------------------- look model

class Look:
    """
    One Leica rendering identity.

    tone_points   : control points (linear luminance -> linear luminance), mid grey 0.1842
    contrast      : extra S around 18.42% grey applied before the control-point curve
    saturation    : global OkLab chroma gain
    vibrance      : extra chroma gain for low-chroma pixels
    bands         : per hue band (deg) -> (hue_shift_deg, chroma_gain, lightness_gain)
    hl_desat      : chroma reduction in the top of the tone scale (Leica airy highlights)
    shadow_desat  : chroma reduction in deep shade (clean, dense blacks)
    split         : (highlight a,b bias, shadow a,b bias) applied in OkLab
    skin          : protection strength for the orange/skin band (0..1)
    mix           : global strength of the colour model (1 = full)
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)


BAND_CENTRES = [25.0, 60.0, 105.0, 150.0, 200.0, 255.0, 300.0, 345.0]
BAND_NAMES = ['red', 'skin', 'yellow', 'green', 'cyan', 'blue', 'purple', 'magenta']


def _band_weight(hue_deg):
    """Smooth partition of unity over the eight bands (periodic, sums to 1)."""
    out = []
    for centre in BAND_CENTRES:
        d = np.abs((hue_deg - centre + 180.0) % 360.0 - 180.0)
        out.append(np.clip(1.0 - d / 45.0, 0.0, 1.0))
    w = np.stack(out, axis=-1)
    total = w.sum(axis=-1, keepdims=True)
    return w / np.where(total < 1e-6, 1.0, total)


def gamut_map(rgb, y_target):
    """Hue-preserving chroma reduction back into [0,1], then exact luminance.

    A saturated red can leave Rec.709 primaries once chroma is pushed; scaling the
    deviation from its own lightness is the only move that keeps hue and lightness
    while removing the clipping that would otherwise destroy the colour.
    """
    y = rgb @ LUMA
    d = rgb - y[..., None]
    pos = d > 1e-7
    neg = d < -1e-7
    with np.errstate(divide='ignore', invalid='ignore'):
        s_pos = (1.0 - y)[..., None] / np.where(pos, d, np.inf)
        s_neg = y[..., None] / np.where(neg, -d, np.inf)
    s_pos = np.where(pos, s_pos, np.inf).min(axis=-1)
    s_neg = np.where(neg, s_neg, np.inf).min(axis=-1)
    scale = np.clip(np.minimum(np.minimum(s_pos, s_neg), 1.0), 0.0, 1.0)
    out = np.clip(y[..., None] + d * scale[..., None], 0.0, 1.0)
    for _ in range(2):
        y2 = np.clip(out @ LUMA, 1e-7, None)
        out = np.clip(out * (y_target / y2)[..., None], 0.0, 1.0)
        dy = out @ LUMA
        dd = out - dy[..., None]
        pos, neg = dd > 1e-7, dd < -1e-7
        with np.errstate(divide='ignore', invalid='ignore'):
            sp = (1.0 - dy)[..., None] / np.where(pos, dd, np.inf)
            sn = dy[..., None] / np.where(neg, -dd, np.inf)
        sp = np.where(pos, sp, np.inf).min(axis=-1)
        sn = np.where(neg, sn, np.inf).min(axis=-1)
        k = np.clip(np.minimum(np.minimum(sp, sn), 1.0), 0.0, 1.0)
        out = np.clip(dy[..., None] + dd * k[..., None], 0.0, 1.0)
    return out


def apply_look(rgb06, look):
    """rgb06: sRGB-encoded 0..1 array (..., 3). Returns sRGB-encoded, same shape."""
    srgb = np.clip(rgb06, 0.0, 1.0)
    rgb = srgb_decode(srgb)

    # 1. exposure (EV), as JTL does on linear input
    rgb = rgb * (2.0 ** look.exposure)

    # 2. master tone curve: the control points own the S shape about 18.42% grey
    #    and the exact black/white anchors, so contrast never drifts the endpoints
    curve = pchip(*look.tone_points)
    y = np.clip(curve(np.clip(rgb @ LUMA, 0.0, 1.0)).astype(np.float32), 0.0, 1.0)

    # carry the chromaticity of the contrast stage at the tone-mapped luminance
    rgb = rgb * (np.clip(y, 1e-6, None) / np.clip(rgb @ LUMA, 1e-6, None))[..., None]
    rgb = np.clip(rgb, 0.0, 1.0)

    # 4. colour model in OkLab: hue and chroma are adjusted, luminance is owned above
    lab = linear_to_oklab(rgb)
    L = lab[..., 0]
    a, b = lab[..., 1], lab[..., 2]
    C = np.sqrt(a * a + b * b)
    h = np.degrees(np.arctan2(b, a)) % 360.0

    # global saturation + vibrance (low chroma gains more, as JTL's natural saturation)
    gain = np.full_like(C, look.saturation)
    if look.vibrance:
        gain = gain * (1.0 + look.vibrance * np.clip(1.0 - C / 0.16, 0.0, 1.0))
    if look.hl_desat:
        gain = gain * (1.0 - look.hl_desat * np.clip((L - 0.74) / 0.26, 0.0, 1.0))
    if look.shadow_desat:
        gain = gain * (1.0 - look.shadow_desat * np.clip((0.20 - L) / 0.20, 0.0, 1.0))
    # chroma noise guard: dark pixels that are barely coloured are almost always
    # sensor chroma noise or JPEG blotches, never pigment. Pull them to neutral
    # instead of letting the look amplify grey-green patches in hair and shade.
    guard = (np.clip((0.34 - L) / 0.34, 0.0, 1.0)
             * np.clip(1.0 - C / 0.055, 0.0, 1.0)
             * look.noise_guard)
    gain = gain * (1.0 - np.clip(guard, 0.0, 0.85))
    C2 = C * gain

    # per-hue character, gated by chroma: an achromatic pixel has no hue to move
    w = _band_weight(h)
    gate = np.clip(C / 0.03, 0.0, 1.0)
    dh = np.zeros_like(C)
    dg = np.zeros_like(C)
    dl = np.zeros_like(C)
    for idx, name in enumerate(BAND_NAMES):
        shift, cgain, lgain = look.bands[name]
        dh = dh + w[..., idx] * shift * gate
        dg = dg + w[..., idx] * (cgain - 1.0) * gate
        dl = dl + w[..., idx] * lgain * gate

    # faces keep their own hue and chroma wherever the orange push would overshoot
    if look.skin:
        skin_w = np.exp(-((h - 38.0) / 16.0) ** 2) * np.exp(-((C - 0.055) / 0.05) ** 2)
        skin_w = skin_w * np.clip((L - 0.35) / 0.15, 0.0, 1.0)
        dh = dh * (1.0 - look.skin * skin_w)
        dg = dg * (1.0 - look.skin * skin_w * 0.7)

    C2 = C2 * (1.0 + dg)
    h2 = np.radians(h + dh)
    y = np.clip(y * (1.0 + dl), 0.0, 1.0)

    # split tone: warm light, faintly cool shade, never a teal/orange cliche
    ha, hb, sa, sb = look.split  # shadow bias stays 0: a tinted shade reads as a cast
    # warm light, but specular white must land neutral: fade the bias out by the top
    hl = np.clip((L - 0.62) / 0.38, 0.0, 1.0) * (1.0 - np.clip((L - 0.93) / 0.07, 0.0, 1.0))
    sh = np.clip((0.34 - L) / 0.34, 0.0, 1.0)
    a2 = np.cos(h2) * C2 + ha * hl + sa * sh
    b2 = np.sin(h2) * C2 + hb * hl + sb * sh

    lab2 = np.stack([np.cbrt(np.clip(y, 1e-6, None)), a2, b2], axis=-1)
    out = gamut_map(oklab_to_linear(lab2), y)

    enc = srgb_encode(out)
    if look.mix < 1.0:
        enc = srgb + (enc - srgb) * look.mix
    return np.clip(enc, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------- LUT writers

def build_grid(size):
    """Photon's .plut order: index = ((b*S + g)*S + r) * 3, r fastest."""
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    r, g, b = np.meshgrid(axis, axis, axis, indexing='xy')  # r g b all (S,S,S)
    # meshgrid(indexing='xy'): shape (S,S,S) with first dim = y. Build explicitly.
    b_idx, g_idx, r_idx = np.meshgrid(axis, axis, axis, indexing='ij')
    grid = np.stack([r_idx, g_idx, b_idx], axis=-1).reshape(-1, 3)
    return grid.astype(np.float32)


def write_plut(path, size, values):
    """values: float32 (size^3*3) in 0..1, already in b-major grid order."""
    assert values.size == size ** 3 * 3
    with open(path, 'wb') as f:
        f.write(struct.pack('<iiii', 0x54554C50, 1, size, 1))
        q = np.clip(values, 0.0, 1.0) * 65535.0
        f.write(np.rint(q).astype('<u2').tobytes())


def write_cube(path, size, grid, values, title):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('TITLE "%s"\n' % title)
        f.write('LUT_3D_SIZE %d\n' % size)
        f.write('DOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n')
        for v in values.reshape(-1, 3):
            f.write('%.6f %.6f %.6f\n' % (v[0], v[1], v[2]))


# ----------------------------------------------------------------- reporting

PATCHES = [
    ('18% grey', (0.466, 0.466, 0.466)),
    ('white 90%', (0.900, 0.900, 0.900)),
    ('shadow 6%', (0.245, 0.245, 0.245)),
    ('skin light', (0.800, 0.600, 0.500)),
    ('skin deep', (0.560, 0.380, 0.290)),
    ('foliage', (0.200, 0.380, 0.140)),
    ('grass sun', (0.420, 0.560, 0.180)),
    ('sky zenith', (0.180, 0.360, 0.640)),
    ('sky haze', (0.680, 0.760, 0.840)),
    ('stone wall', (0.560, 0.520, 0.470)),
    ('brick red', (0.520, 0.180, 0.120)),
    ('car red', (0.680, 0.090, 0.070)),
    ('navy cloth', (0.120, 0.140, 0.240)),
    ('warm lamp', (0.900, 0.720, 0.420)),
]


def report(look, grid, values):
    print('  %-12s %-22s %-22s %s' % ('patch', 'in (sRGB)', 'out (sRGB)', 'dL dC dh'))
    lin_in = srgb_decode(grid)
    lab_in = linear_to_oklab(lin_in)
    lab_out = linear_to_oklab(srgb_decode(values))
    for name, srgb in PATCHES:
        probe = np.array([srgb], np.float32)
        out = apply_look(probe, look)[0]
        li = linear_to_oklab(srgb_decode(probe))[0]
        lo = linear_to_oklab(srgb_decode(out[None]))[0]
        ci = math.hypot(li[1], li[2])
        co = math.hypot(lo[1], lo[2])
        hi = math.degrees(math.atan2(li[2], li[1])) % 360
        ho = math.degrees(math.atan2(lo[2], lo[1])) % 360
        dh = (ho - hi + 180) % 360 - 180
        print('  %-12s %-22s %-22s %+5.3f %+5.3f %6s' % (
            name,
            '%.3f %.3f %.3f' % tuple(srgb),
            '%.3f %.3f %.3f' % tuple(out),
            lo[0] - li[0], co - ci,
            ('%+.1f' % dh) if (ci > 0.012 and co > 0.012) else '  -'))
    # monotonicity of the neutral axis
    axis = np.linspace(0, 1, 256, dtype=np.float32)
    neutral = np.stack([axis, axis, axis], axis=-1)
    mapped = apply_look(neutral, look)[:, 0]
    steps = np.diff(mapped)
    print('  neutral axis: min step %.3e, max step %.3e, monotone=%s' % (
        steps.min(), steps.max(), bool(np.all(steps >= -1e-6))))
    print('  black -> %.4f   white -> %.4f' % (mapped[0], mapped[-1]))
