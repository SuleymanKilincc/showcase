"""Checks which way faces point: the light bake only sees the front of a face.

For every mesh, prints the share of its area that points up, down, towards the pitch and away.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo  # noqa: E402

names, lamps = geo.build_all()
ts = np.linspace(-geo.TH, geo.TH, 4001)
bx, by, nx, ny = geo.curve(ts)
for m in names.values():
    v, f, _, _ = m.arrays()
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(n, axis=1)
    ok = area > 1e-9
    n, area, c = n[ok] / area[ok, None], area[ok] / 2, v[f[ok]].mean(1)
    # Outward direction of the bowl at each face, from the nearest curve sample
    idx = np.empty(len(c), dtype=int)
    for i in range(0, len(c), 4000):
        q = c[i:i + 4000]
        idx[i:i + 4000] = ((q[:, None, 0] - bx - nx * 25) ** 2 + (q[:, None, 1] - by - ny * 25) ** 2).argmin(1)
    out = n[:, 0] * nx[idx] + n[:, 1] * ny[idx]
    tot = area.sum()
    share = lambda k: area[k].sum() / tot
    print(f"{m.name:9s} up {share(n[:, 2] > .5):.2f} down {share(n[:, 2] < -.5):.2f} "
          f"to pitch {share((np.abs(n[:, 2]) <= .5) & (out < -.3)):.2f} away {share((np.abs(n[:, 2]) <= .5) & (out > .3)):.2f}")
