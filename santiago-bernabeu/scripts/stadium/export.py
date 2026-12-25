"""Packs the stadium for the web viewer: one binary, one JSON and a few pictures.

Runs in Blender's own Python (numpy only, no scene):
  python scripts/stadium/export.py BAKE_DIR OUT_DIR

No Draco, meshopt or KTX2: their decoders are WebAssembly, which the site's content policy does not
allow on this page. Instead every stream is planar and delta coded, so plain gzip does the work and
the browser unpacks it with DecompressionStream.
"""

import gzip
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo  # noqa: E402
import looks  # noqa: E402

# Light is stored as (value / LIGHT_MAX) ** (1 / GAMMA) in 8 bits
LIGHT_MAX, GAMMA = 8.0, 2.4
ENV_MAX = 24.0
SKIES = [f'{t}-{w}' for t in ('morning', 'noon', 'golden', 'dusk', 'night') for w in ('clear', 'cloudy')] + ['overcast']


def pack(b, path):
    raw = b''.join(b.parts)
    packed = gzip.compress(raw, 9, mtime=0)
    with open(path, 'wb') as fh:
        fh.write(packed)
    return len(raw), len(packed)


class Bin:
    """Appends typed streams and remembers where each one is."""

    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, arr, delta=False):
        """arr is (n, channels); stored channel by channel. Returns [offset, n, channels, type, delta]."""
        arr = np.asarray(arr)
        if arr.ndim == 1:
            arr = arr[:, None]
        kind = {'uint8': 'u8', 'uint16': 'u16', 'uint32': 'u32', 'int8': 'i8', 'float32': 'f32'}[arr.dtype.name]
        planar = arr.T.copy()
        if delta:
            planar[:, 1:] = planar[:, 1:] - planar[:, :-1]  # wraps round, and unwraps the same way
        width = arr.dtype.itemsize
        raw = planar.reshape(-1)
        if width > 1:
            # Low bytes and high bytes apart: the high ones compress to almost nothing
            raw = np.frombuffer(raw.astype(arr.dtype.newbyteorder('<')).tobytes(), dtype=np.uint8).reshape(-1, width).T
        data = np.ascontiguousarray(raw).tobytes()
        ref = [self.size, arr.shape[0], arr.shape[1], kind, int(delta)]
        self.parts.append(data)
        self.size += len(data)
        return ref


def quantise(v):
    lo, hi = v.min(0), v.max(0)
    span = np.maximum(hi - lo, 1e-6)
    return np.round((v - lo) / span * 65535).astype(np.uint16), [round(float(x), 5) for x in lo], [round(float(x), 5) for x in span]


def encode_light(x, top=LIGHT_MAX):
    return np.clip(np.clip(x, 0, top) / top, 0, 1) ** (1 / GAMMA)


def to_three(v):
    """Blender's z-up to three.js's y-up."""
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def cull(v, f):
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    return f[a > 1e-9]


def write_image(path, rgb8, quality):
    h, w, _ = rgb8.shape
    args = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-i', '-', '-frames:v', '1']
    if quality >= 100:
        args += ['-c:v', 'libwebp', '-lossless', '1', '-compression_level', '6']
    else:
        args += ['-c:v', 'libwebp', '-quality', str(quality), '-compression_level', '6']
    subprocess.run(args + [path], input=rgb8.tobytes(), check=True)
    return os.path.getsize(path)


def dither(x, seed=1):
    """0..1 to 8 bits with a little noise, so slow gradients do not band."""
    rng = np.random.default_rng(seed)
    return np.clip(np.floor(x * 255 + rng.random(x.shape)), 0, 255).astype(np.uint8)


def smooth_atlas(px):
    """Light bakes keep some path-tracing grain. Average along the stadium only (never across
    strips), and only between neighbours that already agree, so shadow edges stay put."""
    x = px[..., :3].astype(np.float32)
    lum = x.mean(-1, keepdims=True)
    acc, weight = x.copy(), np.ones_like(lum)
    for k in range(1, 5):
        for sh in (k, -k):
            y, yl = np.roll(x, sh, 1), np.roll(lum, sh, 1)
            w = np.exp(-((np.log(yl + 0.004) - np.log(lum + 0.004)) / 0.22) ** 2) * math.exp(-(k / 3.0) ** 2)
            acc += y * w
            weight += w
    return acc / weight


def soften(img, k=9):
    """A box blur along both axes, for the evenly lit grass."""
    for axis in (0, 1):
        img = np.apply_along_axis(lambda r: np.convolve(np.pad(r, k // 2, 'edge'), np.ones(k) / k, 'valid'), axis, img)
    return img


def fit(px, h):
    k = px.shape[0] // h
    return px.reshape(h, k, -1, k, 3).mean((1, 3)) if k > 1 else px


def export_light(light, names, bake, out):
    """One of the lights of looks.py: the atlas, the pitch, the reflections, and a file of values per
    vertex and per seat. Returns where the values are."""
    folder = os.path.join(bake, light)
    sizes = []
    atlas = smooth_atlas(np.load(os.path.join(folder, 'atlas.npy')))
    full = encode_light(atlas)
    # Lamps draw fine patterns; a sky does not
    quality = 92 if light == 'lamps' else 88
    sizes.append(write_image(os.path.join(out, f'{light}.webp'), dither(full)[::-1], quality))
    sizes.append(write_image(os.path.join(out, f'{light}-low.webp'), dither((full[:, ::2] + full[:, 1::2]) / 2)[::-1], 86))
    pitch = soften(np.load(os.path.join(folder, 'pitch.npy'))[..., :3])
    sizes.append(write_image(os.path.join(out, f'{light}-pitch.webp'), dither(encode_light(pitch))[::-1][::2, ::2].copy(), 95))
    sizes.append(write_image(os.path.join(out, f'{light}-env.webp'), dither(encode_light(np.load(os.path.join(folder, 'env.npy')), ENV_MAX))[::-1].copy(), 92))

    b = Bin()
    verts = np.load(os.path.join(folder, 'verts.npz'))
    ref = {'verts': {}}
    for name, m in names.items():
        if m.bake != 'vertex':
            continue
        if len(verts[name]) != len(m.arrays()[0]):
            raise RuntimeError(f'{name}: the light bake is older than the geometry, run bake.py again')
        ref['verts'][name] = b.add(dither(encode_light(verts[name])))
    zones = np.load(os.path.join(folder, 'seats.npy'))
    tint = zones.sum(1) / np.maximum(zones.sum((1, 2)), 1e-6)[:, None]
    ref['seats'] = b.add(dither(encode_light(zones.mean(-1)), 2))
    ref['tint'] = b.add(np.round(np.clip(tint, 0, 1) * 255).astype(np.uint8))
    sizes.append(pack(b, os.path.join(out, f'{light}.dat'))[1])
    print(f'light {light}: atlas {sizes[0] / 1e3:.0f} KB (low {sizes[1] / 1e3:.0f}), pitch {sizes[2] / 1e3:.0f}, reflections {sizes[3] / 1e3:.0f}, values {sizes[4] / 1e3:.0f}')
    return ref


def export_sky(name, out):
    """The upper half of a sky, stored against its own brightest value. Returns that value."""
    px = looks.sky(name)
    top = float(min(np.percentile(px, 99.97), 12))
    size = write_image(os.path.join(out, f'{name}.webp'), dither(encode_light(px, top))[::-1], 95)
    low = write_image(os.path.join(out, f'{name}-low.webp'), dither(encode_light(fit(px, px.shape[0] // 2), top))[::-1], 86)
    print(f'sky {name}: up to {top:.2f}, {size / 1e3:.0f} KB (low {low / 1e3:.0f})')
    return round(top, 4)


def main(bake, out):
    os.makedirs(os.path.join(out, 'light'), exist_ok=True)
    os.makedirs(os.path.join(out, 'sky'), exist_ok=True)
    names, lamps = geo.build_all()
    seats = geo.build_seats()
    b = Bin()
    meta = {'lightMax': LIGHT_MAX, 'gamma': GAMMA, 'envMax': ENV_MAX, 'meshes': []}

    # ---- fixed geometry
    for name, m in names.items():
        v, f, uv, lm = m.arrays()
        f = cull(v, f)
        n = geo.smooth_normals(v, f)
        q, lo, span = quantise(to_three(v))
        item = {'name': name, 'material': m.material, 'min': lo, 'span': span, 'pos': b.add(q, True),
                'nrm': b.add(np.round(to_three(n) * 127).astype(np.int8)),
                'idx': b.add(f.astype(np.uint32).ravel(), True)}
        if m.bake in ('atlas', 'pitch'):
            item['lm'] = b.add(np.round(np.clip(lm[:, [0, 2]], 0, 1) * 65535).astype(np.uint16), True)
        if m.material in ('led', 'net', 'slat'):
            item['uv'] = b.add(uv.astype(np.float32))
        meta['meshes'].append(item)

    # ---- seats
    q, lo, span = quantise(to_three(seats[:, :3]))
    yaw = np.arctan2(seats[:, 4], seats[:, 3])  # heading of "away from the pitch"
    meta['seats'] = {
        'count': len(seats), 'min': lo, 'span': span, 'pos': b.add(q, True),
        'yaw': b.add(np.round((yaw + math.pi) / (2 * math.pi) * 65535).astype(np.uint16), True),
        'row': b.add(seats[:, 6].astype(np.uint8), True),
        'number': b.add(seats[:, 7].astype(np.uint8), True),
    }
    meta['seatMeshes'] = []
    ao_file = os.path.join(bake, 'seat_ao.npz')
    ao = np.load(ao_file) if os.path.exists(ao_file) else None
    for level in range(3):
        v, f, w, part = geo.seat_mesh(level)
        keep = cull(v, f)
        # Weld by position within the moulded parts, so their rounded edges shade as one surface
        n = geo.smooth_normals(v, keep)
        if level < 2:
            soft = part == 0
            key = np.round(v * 2e4).astype(np.int64)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.ravel()
            fn = np.cross(v[keep[:, 1]] - v[keep[:, 0]], v[keep[:, 2]] - v[keep[:, 0]])
            acc = np.zeros((inv.max() + 1, 3))
            for i in range(3):
                np.add.at(acc, inv[keep[:, i]], fn)
            acc /= np.maximum(np.linalg.norm(acc, axis=1), 1e-12)[:, None]
            n[soft] = acc[inv][soft]
        extra = np.ones(len(v)) if ao is None or f'l{level}' not in ao else ao[f'l{level}']
        # x along the row, y up, z away from the pitch
        meta['seatMeshes'].append({
            'pos': b.add(np.stack([v[:, 0], v[:, 2], v[:, 1]], -1).astype(np.float32)),
            'nrm': b.add(np.stack([n[:, 0], n[:, 2], n[:, 1]], -1).astype(np.float32)),
            'idx': b.add(keep.astype(np.uint32)[:, ::-1].copy().ravel()),
            'zoneA': b.add(np.round(w[:, :3] * 255).astype(np.uint8)),
            'zoneB': b.add(np.round(w[:, 3:] * 255).astype(np.uint8)),
            'ao': b.add(np.round(np.clip(extra, 0.12, 2) * 127).astype(np.uint8)),
            'part': b.add(part.astype(np.uint8)),
        })

    # ---- sections, for the picker
    sec = []
    order = seats[:, 5].astype(int)
    for i, s in enumerate(geo.SECTIONS):
        idx = np.nonzero(order == i)[0]
        if not len(idx):
            continue
        tier = s.tier
        sec.append({'n': s.number, 'stand': s.stand, 'ring': tier.ring, 'rows': tier.rows,
                    'first': int(idx[0]), 'count': len(idx),
                    't': [round(float(s.t0), 4), round(float(s.t1), 4)],
                    'd': [round(float(tier.row_d[0]), 3), round(float(tier.row_d[-1]), 3)],
                    'z': [round(float(tier.row_z[0]), 3), round(float(tier.row_z[tier.rows - 1]), 3)]})
        if idx[-1] - idx[0] + 1 != len(idx):
            raise RuntimeError('seats of a section must be stored together')
    meta['sections'] = sec
    meta['eye'] = geo.EYE
    meta['curve'] = {'a': geo.A, 'b': geo.B, 'r': geo.R0, 'arc': geo.ARC}

    # ---- lights, for the ray tracer
    lights_json = os.path.join(bake, 'lights.json')
    if os.path.exists(lights_json):
        with open(lights_json) as fh:
            meta.update(json.load(fh))

    meta['lightSets'] = {light: export_light(light, names, bake, os.path.join(out, 'light')) for light in looks.SETS}
    meta['skies'] = {name: export_sky(name, os.path.join(out, 'sky')) for name in SKIES}
    raw, packed = pack(b, os.path.join(out, 'model.dat'))
    with open(os.path.join(out, 'model.json'), 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, separators=(',', ':'))
    print(f'model {raw / 1e6:.1f} MB raw, {packed / 1e6:.2f} MB packed; json {os.path.getsize(os.path.join(out, "model.json")) / 1e3:.0f} KB')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
