# -*- coding: utf-8 -*-
import struct
import numpy as np

A = r'app\src\main\assets\luts\digital'


def load(name):
    raw = open(A + '\\' + name, 'rb').read()
    magic, ver, size, dtype = struct.unpack('<iiii', raw[:16])
    data = np.frombuffer(raw[16:], dtype='<u2').astype(np.float64) / 65535.0
    return magic, ver, size, dtype, data.reshape(-1, 3)


for name in ('standard.plut', 'leica_m9.plut', 'leica_classic.plut', 'leica_vivid.plut'):
    magic, ver, size, dtype, data = load(name)
    s = size
    # index 1 should raise R, index s should raise G, index s*s should raise B
    d1 = data[1] - data[0]
    ds = data[s] - data[0]
    ds2 = data[s * s] - data[0]
    print('%-18s magic=%08x v=%d size=%d dtype=%d  d(1)=%s  d(%d)=%s  d(%d)=%s' % (
        name, magic, ver, size, dtype,
        np.round(d1, 4), s, np.round(ds, 4), s * s, np.round(ds2, 4)))
    print('    corner 0 =', np.round(data[0], 4), ' last =', np.round(data[-1], 4),
          ' count =', data.shape[0], '(expect %d)' % (s ** 3))
