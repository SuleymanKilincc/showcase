"""Stadium geometry, in plain numpy (no Blender here).

Everything in the bowl is a sweep around one closed curve, so a row, a fascia and a roof edge all
share the same parameter `t`. That keeps grids clean, lets sections be simple ranges of `t`, and
gives every swept surface a natural lightmap: one axis runs around the stadium, the other across.

Axes (Blender, metres): x = south, y = east, z = up. The pitch is centred on the origin at z = 0.
Sources for the figures are listed in scripts/stadium/README.md.
"""

import math
import numpy as np

# ---------------------------------------------------------------- the curve

A, B, R0 = 60.5, 41.5, 12.0  # half length, half width and corner radius at the first row (d = 0)
SX, SY = A - R0, B - R0  # half lengths of the straight parts
ARC = 24.0  # length given to a corner in `t`, whatever its real radius

# Segment ends in t, from the middle of the west side towards the south (+x), then east.
T1 = SX
T2 = T1 + ARC
T3 = T2 + 2 * SY
T4 = T3 + ARC
TH = T4 + SX  # the middle of the east side, half way round
TT = 2 * TH


def curve(t):
    """Base point and outward normal for each t (t < 0 is the mirrored, northern half)."""
    t = np.asarray(t, dtype=np.float64)
    t = (t + TH) % TT - TH
    sign = np.where(t < 0, -1.0, 1.0)
    u = np.abs(t)
    x = np.zeros_like(u)
    y = np.zeros_like(u)
    nx = np.zeros_like(u)
    ny = np.zeros_like(u)

    m = u <= T1
    x[m], y[m], nx[m], ny[m] = u[m], -B, 0, -1
    m = (u > T1) & (u <= T2)
    a = -math.pi / 2 + (u[m] - T1) / ARC * math.pi / 2
    x[m], y[m] = SX + R0 * np.cos(a), -SY + R0 * np.sin(a)
    nx[m], ny[m] = np.cos(a), np.sin(a)
    m = (u > T2) & (u <= T3)
    x[m], y[m], nx[m], ny[m] = A, -SY + (u[m] - T2), 1, 0
    m = (u > T3) & (u <= T4)
    a = (u[m] - T3) / ARC * math.pi / 2
    x[m], y[m] = SX + R0 * np.cos(a), SY + R0 * np.sin(a)
    nx[m], ny[m] = np.cos(a), np.sin(a)
    m = u > T4
    x[m], y[m], nx[m], ny[m] = SX - (u[m] - T4), B, 0, 1
    return x * sign, y, nx * sign, ny


def at(t, d, z):
    x, y, nx, ny = curve(t)
    d = np.broadcast_to(d, x.shape)
    return np.stack([x + nx * d, y + ny * d, np.broadcast_to(z, x.shape)], axis=-1)


def speed(t, d):
    """Metres walked per unit of t at offset d."""
    u = np.abs((np.asarray(t, dtype=np.float64) + TH) % TT - TH)
    corner = ((u > T1) & (u < T2)) | ((u > T3) & (u < T4))
    return np.where(corner, (R0 + d) * math.pi / 2 / ARC, 1.0)


def arc_table(t0, t1, d, n=400):
    """t samples and the metres walked to each, for placing things at even real distances."""
    ts = np.linspace(t0, t1, n)
    mid = (ts[1:] + ts[:-1]) / 2
    s = np.concatenate([[0], np.cumsum(speed(mid, d) * np.diff(ts))])
    return ts, s


def loop_samples(t0, t1, corner_step=1.0, straight_step=13.0, extra=()):
    """t values that follow the corners closely and the straights loosely."""
    keep = {round(float(t0), 5), round(float(t1), 5)}
    knots = [-TH, -T4, -T3, -T2, -T1, 0, T1, T2, T3, T4, TH]
    for a, b in zip(knots[:-1], knots[1:]):
        lo, hi = max(a, t0), min(b, t1)
        if hi - lo < 1e-6:
            continue
        mid = abs((lo + hi) / 2)
        corner = T1 < mid < T2 or T3 < mid < T4
        n = max(1, int(math.ceil((hi - lo) / (corner_step if corner else straight_step))))
        keep.update(round(float(v), 5) for v in np.linspace(lo, hi, n + 1))
    keep.update(round(float(v), 5) for v in extra if t0 <= v <= t1)
    out = np.array(sorted(keep))
    good = np.concatenate([[True], np.diff(out) > 1e-3])
    return out[good]


# ---------------------------------------------------------------- the stands

SEAT = 0.50  # seat spacing
AISLE = 1.15  # stair width
EYE = 1.18  # seated eye height above the tread
E0 = T4 - 7.0  # where the main (east) stand takes over in the upper rings


class Tier:
    def __init__(self, ring, d, z, rows, tread, riser0, riser1, t0=-TH, t1=TH, layout=None, name='', front='rail'):
        self.ring, self.d, self.z, self.rows = ring, d, z, rows
        self.tread, self.t0, self.t1 = tread, t0, t1
        self.name, self.front = name, front
        self.risers = np.linspace(riser0, riser1, rows)
        self.row_d = d + tread * np.arange(rows + 1)
        self.row_z = z + np.concatenate([[0], np.cumsum(self.risers)])
        self.layout = layout
        self.closed = t1 - t0 > TT - 1e-3

    @property
    def back(self):
        return float(self.row_d[-1]), float(self.row_z[self.rows - 1])


def edges(t_values, counts):
    out = [t_values[0]]
    for (a, b), n in zip(zip(t_values[:-1], t_values[1:]), counts):
        out += list(np.linspace(a, b, n + 1)[1:])
    return out


# Section edges on the southern half, from the middle of the west side. Rings 0-3 have 17
# sections a side and rings 4-6 have 23, as on the published seating plan; even numbers run
# south from the west halfway line and odd numbers run north.
LOW = edges([0, T1, T2, T3, T4, TH], [4, 1, 7, 1, 4])
UP = edges([0, T1, T2, T3, T4, TH], [4, 4, 7, 4, 4])
UP_W = [t for t in UP if t < E0 - 2] + [E0]
UP_E = [E0] + [t for t in UP if t > E0 + 2]
TOP_E = edges([E0, T4 + 2, TH], [1, 5])

TIERS = [
    Tier(0, 0.0, 0.95, 10, 0.80, 0.24, 0.30, layout=(LOW, 1), name='lower', front='pitch'),
    Tier(1, 9.4, 4.35, 17, 0.80, 0.34, 0.43, layout=(LOW, 1), name='lower-back', front='wall'),
    Tier(2, 17.6, 12.6, 9, 0.80, 0.44, 0.48, layout=(LOW, 1), name='club', front='glass'),
    Tier(3, 26.0, 17.4, 10, 0.80, 0.48, 0.52, layout=(LOW, 1), name='first', front='rail'),
    # West, north and south
    Tier(4, 27.4, 25.0, 12, 0.79, 0.54, 0.57, -E0, E0, (UP_W, 1), 'second', 'rail'),
    Tier(5, 34.4, 33.6, 10, 0.78, 0.58, 0.60, -E0, E0, (UP_W, 1), 'third', 'rail'),
    Tier(6, 41.0, 40.4, 9, 0.77, 0.60, 0.62, -E0, E0, (UP_W, 1), 'fourth', 'rail'),
    # The main stand on the east side: more, shallower tiers
    Tier(4, 30.6, 24.0, 8, 0.80, 0.52, 0.54, E0, TT - E0, (UP_E, len(UP_W)), 'second', 'rail'),
    Tier(5, 36.2, 29.6, 8, 0.80, 0.55, 0.57, E0, TT - E0, (UP_E, len(UP_W)), 'third', 'rail'),
    Tier(6, 41.8, 35.2, 8, 0.80, 0.57, 0.59, E0, TT - E0, (UP_E, len(UP_W)), 'fourth', 'rail'),
    Tier(7, 47.4, 41.2, 7, 0.80, 0.59, 0.61, E0, TT - E0, (TOP_E, 1), 'fifth', 'rail'),
]


def stand_of(t):
    u = abs((t + TH) % TT - TH)
    if u < (T1 + T2) / 2:
        return 'west'
    if u > (T3 + T4) / 2:
        return 'east'
    return 'south' if ((t + TH) % TT - TH) > 0 else 'north'


class Section:
    pass


def build_sections():
    """One Section per numbered block, both halves."""
    out = []
    for ti, tier in enumerate(TIERS):
        cuts, first = tier.layout
        for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            k = first + i
            for side in (1, -1):
                s = Section()
                s.tier, s.ti, s.side = tier, ti, side
                s.number = tier.ring * 100 + (2 * k if side > 0 else 2 * k - 1)
                s.t0, s.t1 = (a, b) if side > 0 else (-b, -a)
                s.stand = stand_of((s.t0 + s.t1) / 2)
                out.append(s)
    return out


SECTIONS = build_sections()

# Vomitories: openings in the terraces, on every second aisle. rows = (first, last+1) removed.
VOM_ROWS = {(1, 0): (9, 14), (4, 0): (4, 8), (5, 0): (3, 7), (4, 1): (3, 6), (5, 1): (3, 6), (6, 1): (3, 6)}
VOM_W = 2.6


def tier_key(tier):
    return tier.ring, 1 if tier.t0 > 0 else 0


# The corner blocks of the lower rings are up to 65 m wide, so stairs run through them too
CORNER_AISLES = [t + ARC * k / 4 for t in (T1, T3) for k in (1, 2, 3)]


def aisle_ts(tier):
    cuts, _ = tier.layout
    ts = set()
    for c in cuts + (CORNER_AISLES if tier.closed else []):
        for v in (c, -c):
            ts.add(round(float(v), 5))
    out = sorted(ts)
    # +TH and -TH are the same place
    return [t for t in out if not (abs(t + TH) < 1e-4)]


def vomitories():
    out = []
    for ti, tier in enumerate(TIERS):
        rows = VOM_ROWS.get(tier_key(tier))
        if not rows:
            continue
        inner = [t for t in aisle_ts(tier) if abs(abs(t) - E0) > 0.1]
        for j, t in enumerate(inner):
            if j % 2 == 0 or abs(t) < 0.01 or abs(abs(t) - TH) < 0.01:
                continue
            half = VOM_W / 2 / float(speed(np.array([t]), tier.row_d[rows[0]])[0])
            out.append((ti, t, half, rows))
    return out


VOMS = vomitories()

DUGOUT = 17.0  # the benches take the first rows of the east side, this far either side of halfway
PALCO = 13.0  # and the presidential box the middle of the next ring


def blocked(tier, row, t):
    """True where there is no ordinary seat."""
    u = np.abs((t + TH) % TT - TH)
    out = np.zeros(len(t), dtype=bool)
    if tier.ring == 0 and row < 7:
        out |= u > TH - DUGOUT
    ti = TIERS.index(tier)
    for vi, vt, half, (r0, r1) in VOMS:
        if vi == ti and r0 - 1 <= row < r1:
            gap = np.abs((t - vt + TH) % TT - TH)
            scale = float(speed(np.array([vt]), tier.row_d[r0])[0]) / speed(t, tier.row_d[row])
            out |= gap < half * scale + 0.3 / speed(t, tier.row_d[row])
    return out


def build_seats():
    """Every seat: position (centre of the back rest foot), heading, section, row and number."""
    rec = []
    for si, s in enumerate(SECTIONS):
        tier = s.tier
        for r in range(tier.rows):
            d = tier.row_d[r] + tier.tread * 0.62
            ts, dist = arc_table(s.t0, s.t1, d, 120)
            length = dist[-1] - AISLE
            n = int(length // SEAT)
            if n < 1:
                continue
            start = (dist[-1] - (n - 1) * SEAT) / 2
            t = np.interp(start + SEAT * np.arange(n), dist, ts)
            place = start + SEAT * np.arange(n)
            seat = np.ones(n, dtype=bool)
            for a in aisle_ts(tier):
                if s.t0 + 1e-3 < a < s.t1 - 1e-3:
                    seat &= np.abs(place - np.interp(a, ts, dist)) > (AISLE + SEAT) / 2 - 0.05
            keep = seat & ~blocked(tier, r, t)
            # Seat 1 is always the one nearest the west halfway line end of the block.
            number = np.cumsum(seat) if s.side > 0 else np.cumsum(seat[::-1])[::-1]
            x, y, nx, ny = curve(t)
            for k in np.nonzero(keep)[0]:
                rec.append((x[k] + nx[k] * d, y[k] + ny[k] * d, tier.row_z[r], nx[k], ny[k], si, r + 1, number[k], t[k], d))
    return np.array(rec, dtype=np.float64)


# ---------------------------------------------------------------- meshes


class Mesh:
    """A growing triangle soup with shared vertices, a material name and two sets of UVs."""

    def __init__(self, name, material, bake='vertex'):
        self.name, self.material, self.bake = name, material, bake
        self.v, self.f, self.uv, self.lm = [], [], [], []
        self.n = 0

    def add(self, v, f, uv=None, lm=None):
        v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
        f = np.asarray(f, dtype=np.int64).reshape(-1, 3)
        self.v.append(v)
        self.f.append(f + self.n)
        self.uv.append(np.zeros((len(v), 2)) if uv is None else np.asarray(uv, dtype=np.float64).reshape(-1, 2))
        self.lm.append(np.zeros((len(v), 3)) if lm is None else np.asarray(lm, dtype=np.float64).reshape(-1, 3))
        self.n += len(v)

    def add_facing(self, v, f, towards):
        """Adds a flat piece, turned so that its front looks `towards` a direction."""
        v, f = np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)
        a, b, c = v[f[0]]
        self.add(v, f if np.dot(np.cross(b - a, c - a), towards) > 0 else f[:, ::-1])

    def arrays(self):
        return (np.concatenate(self.v), np.concatenate(self.f), np.concatenate(self.uv), np.concatenate(self.lm))

    # -- helpers

    def split(self, limit):
        """Halves every edge longer than `limit` metres until none is left. Light per vertex needs
        points in the open part of a large face, not only corners that end inside other parts."""
        v, f, uv, lm = self.arrays()
        v, uv, lm, todo, done = list(v), list(uv), list(lm), f.tolist(), []
        halves = {}

        def middle(a, b):
            if np.linalg.norm(v[a] - v[b]) <= limit:
                return None
            key = (min(a, b), max(a, b))
            if key not in halves:
                halves[key] = len(v)
                for data in (v, uv, lm):
                    data.append((data[a] + data[b]) / 2)
            return halves[key]

        while todo:
            a, b, c = todo.pop()
            ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
            if ab is None and bc is None and ca is None:
                done.append([a, b, c])
                continue
            # Walk round the outline and cut it into a fan, starting from a new point
            ring = [k for k in (a, ab, b, bc, c, ca) if k is not None]
            while ring[0] not in (ab, bc, ca):
                ring = ring[1:] + ring[:1]
            if len(ring) == 6:
                todo += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
            else:
                todo += [[ring[0], ring[i], ring[i + 1]] for i in range(1, len(ring) - 1)]
        self.v, self.uv, self.lm = [np.array(v)], [np.array(uv)], [np.array(lm)]
        self.f, self.n = [np.array(done, dtype=np.int64)], len(v)

    def box(self, centre, size, right=(1, 0, 0), up=(0, 0, 1), skip=()):
        """A box from its centre, full sizes and two axes. Faces do not share vertices (hard edges)."""
        r = np.asarray(right, dtype=np.float64)
        r = r / np.linalg.norm(r)
        u = np.asarray(up, dtype=np.float64)
        u = u - r * np.dot(u, r)
        u = u / np.linalg.norm(u)
        w = np.cross(u, r)
        c = np.asarray(centre, dtype=np.float64)
        h = np.asarray(size, dtype=np.float64) / 2
        ax = [r * h[0], w * h[1], u * h[2]]  # x right, y depth, z up
        for i, (n, a, b) in enumerate([(0, 1, 2), (1, 2, 0), (2, 0, 1)]):
            for sgn in (1, -1):
                key = '+-'[sgn < 0] + 'xyz'[i]
                if key in skip:
                    continue
                o = c + ax[n] * sgn
                p, q = ax[a], ax[b]
                quad = [o - p - q, o + p - q, o + p + q, o - p + q]
                if sgn < 0:
                    quad = quad[::-1]
                s0, s1 = np.linalg.norm(p) * 2, np.linalg.norm(q) * 2
                self.add(quad, [[0, 1, 2], [0, 2, 3]], [[0, 0], [s0, 0], [s0, s1], [0, s1]])

    def tube(self, p, q, radius, sides=6, caps=False):
        p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
        axis = q - p
        length = np.linalg.norm(axis)
        if length < 1e-6:
            return
        axis = axis / length
        ref = np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0])
        a = np.cross(axis, ref)
        a /= np.linalg.norm(a)
        b = np.cross(axis, a)
        ang = np.arange(sides) / sides * 2 * math.pi
        ring = np.outer(np.cos(ang), a) + np.outer(np.sin(ang), b)
        v = np.concatenate([p + ring * radius, q + ring * radius])
        f = []
        for i in range(sides):
            j = (i + 1) % sides
            f += [[i, j, i + sides], [j, j + sides, i + sides]]
        self.add(v, f)

    def tubes_along(self, points, radius, sides=6, closed=False):
        """One smooth tube through a list of points."""
        p = np.asarray(points, dtype=np.float64)
        n = len(p)
        if closed:
            tang = np.roll(p, -1, 0) - np.roll(p, 1, 0)
        else:
            tang = np.gradient(p, axis=0)
        tang /= np.linalg.norm(tang, axis=1)[:, None]
        ref = np.tile([0, 0, 1.0], (n, 1))
        steep = np.abs(tang[:, 2]) > 0.9
        ref[steep] = [1.0, 0, 0]
        a = np.cross(tang, ref)
        a /= np.linalg.norm(a, axis=1)[:, None]
        b = np.cross(tang, a)
        ang = np.arange(sides) / sides * 2 * math.pi
        v = p[:, None, :] + radius * (np.cos(ang)[None, :, None] * a[:, None, :] + np.sin(ang)[None, :, None] * b[:, None, :])
        f = []
        last = n if closed else n - 1
        for i in range(last):
            k = (i + 1) % n
            for s in range(sides):
                s2 = (s + 1) % sides
                f += [[i * sides + s, i * sides + s2, k * sides + s], [i * sides + s2, k * sides + s2, k * sides + s]]
        self.add(v.reshape(-1, 3), f)


# -- the lightmap atlas for swept surfaces: strips stacked in v, t runs along u

LM_W, LM_H = 4096, 1280


class Atlas:
    """Hands out strips. The upper rings of the main stand and of the other three sides never share
    a `t`, so they can share strips: such a pair passes the same key."""

    def __init__(self):
        self.y = 2
        self.shared = {}

    def strip(self, texels, key=None):
        if key is not None and key in self.shared:
            y0, had = self.shared[key]
            if had >= texels:
                return y0, had
        y0 = self.y
        self.y += int(texels) + 1
        if self.y > LM_H:
            raise RuntimeError('lightmap atlas is full')
        if key is not None:
            self.shared[key] = (y0, texels)
        return y0, texels


ATLAS = Atlas()


def lm_u(t):
    """Round the stadium along the atlas width. A sweep past the middle of the east side (the main
    stand's upper rings) takes the part that the other three sides leave free."""
    t = np.asarray(t, dtype=np.float64)
    if t[-1] > TH + 1e-6:
        f = 2 * E0 / TT + (t - t[0]) / TT
    elif t[0] > -TH + 1e-6:
        f = (t - t[0]) / TT
    else:
        f = (t + TH) / TT
    return (4 + f * (LM_W - 8)) / LM_W


def sweep(mesh, ts, profile, texels_per_m=3.0, mask=None, flip=False, min_texels=3, key=None):
    """Sweep an open profile [(d, z), ...] along ts, one flat facet per profile edge.

    The profile runs with the stadium's outside on its left when `flip` is false; each edge gets
    its own vertices (crisp folds) and its own strip of the lightmap.
    mask(i, tm) may drop quads: i is the profile edge, tm the middle t of each quad.
    """
    ts = np.asarray(ts, dtype=np.float64)
    n = len(ts)
    x, y, nx, ny = curve(ts)
    d_ref = float(np.mean([p[0] for p in profile]))
    fine_t, fine_s = arc_table(ts[0], ts[-1], d_ref, 2000)
    along = np.interp(ts, fine_t, fine_s)
    tm = (ts[1:] + ts[:-1]) / 2
    uu = lm_u(ts)
    across = 0.0
    for i, ((d0, z0), (d1, z1)) in enumerate(zip(profile[:-1], profile[1:])):
        width = math.hypot(d1 - d0, z1 - z0)
        if width < 1e-6:
            continue
        y0, tall = ATLAS.strip(max(min_texels, int(math.ceil(width * texels_per_m))), None if key is None else (key, i))
        # Baking fills whole texels; drawing samples between the first and last texel centres,
        # so neighbouring strips never bleed in.
        full, inner = (y0 / LM_H, (y0 + tall) / LM_H), ((y0 + 0.5) / LM_H, (y0 + tall - 0.5) / LM_H)
        lo = np.stack([x + nx * d0, y + ny * d0, np.full(n, z0)], -1)
        hi = np.stack([x + nx * d1, y + ny * d1, np.full(n, z1)], -1)
        keep = np.ones(n - 1, dtype=bool) if mask is None else mask(i, tm)
        q = np.nonzero(keep)[0]
        f = np.concatenate([np.stack([q, q + 1, q + 1 + n], -1), np.stack([q, q + 1 + n, q + n], -1)])
        if flip:
            f = f[:, ::-1]
        lm = np.concatenate([np.stack([uu, np.full(n, full[k]), np.full(n, inner[k])], -1) for k in (0, 1)])
        uv = np.concatenate([np.stack([along, np.full(n, across)], -1), np.stack([along, np.full(n, across + width)], -1)])
        mesh.add(np.concatenate([lo, hi]), f, uv, lm)
        across += width


def tier_ts(tier, extra=()):
    more = list(extra)
    ti = TIERS.index(tier)
    for vi, vt, half, _ in VOMS:
        if vi == ti:
            for v in (vt - half, vt + half):
                w = v
                if tier.t0 > 0 and w < 0:
                    w += TT
                more.append(w)
    if tier.ring == 0:
        more += [TH - DUGOUT, -TH + DUGOUT]
    return loop_samples_wrapped(tier.t0, tier.t1, more)


def loop_samples_wrapped(t0, t1, extra=(), corner_step=1.0, straight_step=13.0):
    if t1 <= TH + 1e-6:
        return loop_samples(t0, t1, corner_step, straight_step, extra)
    a = loop_samples(t0, TH, corner_step, straight_step, [e for e in extra if e <= TH])
    b = loop_samples(-TH, t1 - TT, corner_step, straight_step, [e - TT for e in extra if e > TH]) + TT
    return np.concatenate([a, b[1:]])


def wrap_t(t):
    return (np.asarray(t) + TH) % TT - TH


# ---------------------------------------------------------------- the bowl


def build_terraces(m, soffit, fascia):
    for ti, tier in enumerate(TIERS):
        ts = tier_ts(tier)
        pair = None if tier.closed or tier.ring == 7 else tier.ring
        voms = [(vt, half, rows) for vi, vt, half, rows in VOMS if vi == ti]

        def hole(tm, row, voms=voms, tier=tier):
            keep = np.ones(len(tm), dtype=bool)
            for vt, half, (r0, r1) in voms:
                if r0 <= row < r1:
                    keep &= np.abs(wrap_t(tm - vt)) > half
            if tier.ring == 0 and row < 7:
                keep &= np.abs(wrap_t(tm)) < TH - DUGOUT
            return keep

        for r in range(tier.rows):
            d0, d1 = tier.row_d[r], tier.row_d[r + 1]
            z = tier.row_z[r]
            top = tier.row_z[r + 1] if r + 1 < tier.rows else z
            sweep(m, ts, [(d0, z), (d1, z)], 3.4, lambda i, tm, r=r: hole(tm, r), flip=True, min_texels=4, key=pair and (pair, r, 'tread'))
            if r + 1 < tier.rows:
                sweep(m, ts, [(d1, z), (d1, top)], 3.4, lambda i, tm, r=r: hole(tm, r) & hole(tm, r + 1), flip=True, min_texels=3, key=pair and (pair, r, 'riser'))

        # Front edge, underside and the wall behind the last row
        d0, z0 = tier.row_d[0], tier.row_z[0]
        db, zb = tier.back
        if tier.ring == 0:
            sweep(fascia, ts, [(d0, -0.05), (d0, z0 + 0.45), (d0 + 0.18, z0 + 0.45), (d0 + 0.18, z0)], 3,
                  lambda i, tm: np.abs(wrap_t(tm)) < TH - DUGOUT, flip=True)
        elif tier.ring == 1:
            prev = TIERS[0]
            sweep(m, ts, [(prev.row_d[-1], prev.row_z[-2]), (d0, prev.row_z[-2])], 3, flip=True)
            sweep(fascia, ts, [(d0, prev.row_z[-2]), (d0, z0 + 0.5), (d0 + 0.2, z0 + 0.5), (d0 + 0.2, z0)], 3, flip=True)
        else:
            deep = 1.15 if tier.ring in (2, 4) else 0.75
            lip = 0.28
            sweep(fascia, ts, [(d0 - lip, z0 - deep), (d0 - lip, z0 + 0.42), (d0 - 0.04, z0 + 0.42), (d0 - 0.04, z0)], 3, flip=True, key=pair and (pair, 'fascia'))
            slope = (zb - z0) / (db - d0)
            under = [(d0 - lip, z0 - deep), (d0 + 0.5, z0 - deep), (db + 1.4, z0 - deep + slope * (db + 0.9 - d0))]
            sweep(soffit, ts, under, 1.4, key=pair and (pair, 'under'))
        # Concourse behind the last row
        nxt = zb + 2.7
        sweep(m, ts, [(db, zb), (db + 1.4, zb)], 3, flip=True, key=pair and (pair, 'walk'))
        # Ring 0 and 2 run on into the next one; boxes stand behind rings 3 and 4
        if tier.ring not in (0, 2, 3, 4):
            sweep(soffit, ts, [(db + 1.4, zb), (db + 1.4, nxt)], 2, flip=True, key=pair and (pair, 'wall'))


def build_aisles(m, edge):
    """A half step in front of every row on every aisle, with a pale nosing."""
    for ti, tier in enumerate(TIERS):
        for t in aisle_ts(tier):
            if abs(abs(t) - E0) < 0.1:
                shift = 0.75 if (tier.t0 > 0) == (t > 0) else -0.75
            else:
                shift = 0.0
            for r in range(tier.rows - 1):
                if blocked(tier, r, np.array([t]))[0]:
                    continue
                d1 = tier.row_d[r + 1]
                rise = tier.risers[r]
                x, y, nx, ny = [float(v[0]) for v in curve(np.array([t]))]
                right = np.array([-ny, nx, 0])
                depth = tier.tread * 0.45
                c = np.array([x + nx * (d1 - depth / 2), y + ny * (d1 - depth / 2), tier.row_z[r] + rise / 4]) + right * shift
                m.box(c, (AISLE - 0.05, depth, rise / 2), right, skip=('-z',))
                for dz, dd in ((rise / 2, d1 - depth + 0.03), (rise, d1 + 0.03)):
                    c2 = np.array([x + nx * dd, y + ny * dd, tier.row_z[r] + dz + 0.004]) + right * shift
                    edge.box(c2, (AISLE - 0.05, 0.055, 0.008), right, skip=('-z', '+x', '-x', '+y', '-y'))


def build_voms(m, dark, lamp):
    for ti, vt, half, (r0, r1) in VOMS:
        tier = TIERS[ti]
        x, y, nx, ny = [float(v[0]) for v in curve(np.array([vt]))]
        right = np.array([-ny, nx, 0.0])
        out = np.array([nx, ny, 0.0])
        base = np.array([x, y, 0.0])
        zf = tier.row_z[r0]
        d0, d1 = tier.row_d[r0], tier.row_d[r1]
        top = tier.row_z[r1] + 0.95
        w = VOM_W
        depth = d1 - d0
        # Side walls, back wall over the door, floor and the dark passage behind it
        # Parapets that climb with the rows
        for sgn in (1, -1):
            prof = [(d0 - 0.02, zf + 0.98), (d1 + 0.05, top)]
            foot = zf - 0.4
            for off, face in ((w / 2, -1), (w / 2 + 0.13, 1)):
                q = [base + out * d + right * sgn * off + np.array([0, 0, z]) for d, z in
                     ((prof[0][0], foot), (prof[1][0], foot), prof[1], prof[0])]
                m.add_facing(q, [[0, 1, 2], [0, 2, 3]], right * sgn * face)
            cap = [base + out * d + right * sgn * o + np.array([0, 0, z]) for (d, z) in prof for o in (w / 2, w / 2 + 0.13)]
            m.add_facing(cap, [[0, 1, 3], [0, 3, 2]], (0, 0, 1))
            end = [base + out * prof[0][0] + right * sgn * o + np.array([0, 0, z]) for z in (foot, prof[0][1]) for o in (w / 2, w / 2 + 0.13)]
            m.add_facing(end, [[0, 1, 3], [0, 3, 2]], -out)
        c = base + out * (d1 + 0.05)
        door = zf + 2.15
        m.box(c + np.array([0, 0, (door + top) / 2]), (w + 0.26, 0.16, top - door), right)
        m.box(base + out * (d0 + (depth + 3) / 2) + np.array([0, 0, zf - 0.02]), (w, depth + 3, 0.04), right)
        for sgn in (1, -1):
            dark.box(base + out * (d1 + 1.6) + right * sgn * (w / 2) + np.array([0, 0, (zf + door) / 2]), (0.08, 3.1, door - zf), right)
        dark.box(base + out * (d1 + 3.1) + np.array([0, 0, (zf + door) / 2]), (w, 0.08, door - zf), right)
        dark.box(base + out * (d1 + 1.6) + np.array([0, 0, door + 0.04]), (w, 3.1, 0.08), right)
        lamp.box(base + out * (d1 + 1.5) + np.array([0, 0, door - 0.03]), (1.2, 0.18, 0.04), right)


def build_rails(rail, glass):
    for tier in TIERS:
        d0, z0 = tier.row_d[0], tier.row_z[0]
        if tier.ring in (0, 1):
            continue
        ts = loop_samples_wrapped(tier.t0, tier.t1, (), 1.6, 26)
        closed = tier.closed
        pts = ts[:-1] if closed else ts
        for h in ((1.02,) if tier.front == 'glass' else (0.78, 1.06)):
            rail.tubes_along(at(wrap_t(pts), d0 - 0.16, z0 + h), 0.026, 6, closed)
        fine_t, fine_s = arc_table(tier.t0, tier.t1, d0, 3000)
        n = int(fine_s[-1] // 2.0)
        for t in np.interp(np.arange(n) * fine_s[-1] / n, fine_s, fine_t):
            p = at(np.array([wrap_t(t)]), d0 - 0.16, z0 + 0.4)[0]
            rail.tube(p, p + [0, 0, 0.64], 0.02, 5)
        if tier.front == 'glass':
            x, y, nx, ny = curve(wrap_t(ts))
            lo = np.stack([x + nx * (d0 - 0.16), y + ny * (d0 - 0.16), np.full(len(ts), z0 + 0.42)], -1)
            hi = lo + [0, 0, 0.56]
            k = np.arange(len(ts) - 1)
            nn = len(ts)
            f = np.concatenate([np.stack([k, k + 1 + nn, k + 1], -1), np.stack([k, k + nn, k + 1 + nn], -1)])
            glass.add(np.concatenate([lo, hi]), f)


def aisle_rails():
    """Where the hoop handrails stand beside the stairs of the steep rings: (x, y, z, nx, ny, rise)."""
    out = []
    for tier in TIERS:
        if tier.ring < 2:
            continue
        for t in aisle_ts(tier):
            if abs(abs(t) - E0) < 0.1:
                continue
            for r in range(1, tier.rows - 1, 2):
                if blocked(tier, r, np.array([t]))[0]:
                    continue
                x, y, nx, ny = [float(v[0]) for v in curve(np.array([t]))]
                d = tier.row_d[r] + tier.tread * 0.2
                side = AISLE / 2 - 0.07
                out.append((x + nx * d - ny * side, y + ny * d + nx * side, tier.row_z[r], nx, ny, tier.risers[r]))
    return np.array(out)


def build_hoops(rail):
    for x, y, z, nx, ny, rise in aisle_rails():
        side = [(0, 0), (0.0, 0.78), (0.07, 0.90), (0.62, 0.90 + rise * 0.8), (0.72, 0.80 + rise * 0.8), (0.72, rise)]
        rail.tubes_along([[x + nx * a, y + ny * a, z + b] for a, b in side], 0.021, 5)


def build_boxes(wall, glow, frame):
    """Glazed hospitality boxes, warm inside, in the gaps between the big rings."""
    rows = [
        # d of the glass, floor z, height, t range
        (35.2, 22.3, 2.35, -E0, E0),
        (38.2, 31.2, 2.2, -E0, E0),
        (35.2, 21.9, 2.0, E0, TT - E0),
        (38.4, 28.0, 1.5, E0, TT - E0),
    ]
    for j, (d, z, h, t0, t1) in enumerate(rows):
        pair = ('box', j % 2)
        ts = loop_samples_wrapped(t0, t1, (), 1.6, 26)
        sweep(wall, ts, [(d + 3.2, z), (d + 3.2, z + h)], 1.5, flip=True, key=(pair, 0))
        sweep(wall, ts, [(d, z), (d + 3.2, z)], 1.0, flip=True, key=(pair, 1))
        sweep(wall, ts, [(d, z + h), (d + 3.2, z + h)], 1.0, key=(pair, 2))
        sweep(wall, ts, [(d, z - 0.35), (d, z)], 1.0, flip=True, key=(pair, 3))
        fine_t, fine_s = arc_table(t0, t1, d, 3000)
        n = int(fine_s[-1] // 4.5)
        for t in np.interp((np.arange(n) + 0.5) * fine_s[-1] / n, fine_s, fine_t):
            x, y, nx, ny = [float(v[0]) for v in curve(np.array([wrap_t(t)]))]
            right, out = np.array([-ny, nx, 0.0]), np.array([nx, ny, 0.0])
            base = np.array([x, y, 0.0])
            frame.box(base + out * (d + 1.6) + right * 2.2 + [0, 0, z + h / 2], (0.12, 3.2, h), right)
            glow.box(base + out * (d + 1.9) + [0, 0, z + h - 0.03], (2.4, 0.22, 0.04), right)


# ---------------------------------------------------------------- roof and screen

OPEN_D = -3.6  # the roof opening, just inside the touchlines
SCREEN_D = -2.4
SCREEN_TOP = 47.2


def screen_height(t):
    """6.5 m on the long sides and corners, 11 m behind the goals."""
    u = np.abs(wrap_t(t))
    a, b = T2 + 1.0, T3 - 1.0
    k = np.clip(np.minimum(u - a, b - u) / 6.0 + 1.0, 0, 1)
    k = k * k * (3 - 2 * k)
    return 6.5 + 4.5 * k


def build_screen(led, casing, steel):
    ts = loop_samples(-TH, TH, 1.0, 3.0)
    x, y, nx, ny = curve(ts)
    h = screen_height(ts)
    lean = math.tan(math.radians(8))
    n = len(ts)

    def ring(d, z):
        return np.stack([x + nx * d, y + ny * d, np.broadcast_to(z, (n,))], -1)

    fine_t, fine_s = arc_table(-TH, TH, SCREEN_D, 4000)
    u = np.interp(ts, fine_t, fine_s)
    top, bottom = ring(SCREEN_D, SCREEN_TOP), ring(SCREEN_D + h * lean, SCREEN_TOP - h)
    k = np.arange(n - 1)
    f = np.concatenate([np.stack([k, k + 1, k + 1 + n], -1), np.stack([k, k + 1 + n, k + n], -1)])
    # Seen from the pitch t runs right to left, so u counts back: metres along, then metres down
    u = u[-1] - u
    uv = np.concatenate([np.stack([u, np.zeros(n)], -1), np.stack([u, h], -1)])
    led.add(np.concatenate([top, bottom]), f, uv)
    b_top, b_bot = ring(SCREEN_D + 0.7, SCREEN_TOP + 0.1), ring(SCREEN_D + 0.7 + h * lean, SCREEN_TOP - h - 0.1)
    casing.add(np.concatenate([b_top, b_bot]), f[:, ::-1])
    f_top, f_bot = ring(SCREEN_D - 0.06, SCREEN_TOP + 0.1), ring(SCREEN_D - 0.06 + h * lean, SCREEN_TOP - h - 0.1)
    casing.add(np.concatenate([f_top, b_top]), f)
    casing.add(np.concatenate([f_bot, b_bot]), f[:, ::-1])
    # The frame that carries the cabinets, seen from the seats behind the screen
    away = np.stack([nx, ny, 0 * nx], -1) * 0.16
    for share in (0.02, 0.34, 0.66, 0.98):
        steel.tubes_along(((b_top * (1 - share) + b_bot * share) + away)[:-1], 0.07, 4, True)
    ft, fs = arc_table(-TH, TH, SCREEN_D + 0.7, 4000)
    ribs = np.interp((np.arange(120) + 0.5) * fs[-1] / 120, fs, ft)
    rh = screen_height(ribs)
    hi, lo = at(ribs, SCREEN_D + 0.86, SCREEN_TOP + 0.1), at(ribs, SCREEN_D + 0.86 + rh * lean, SCREEN_TOP - rh - 0.1)
    for a, b in zip(hi, lo):
        steel.tube(a, b, 0.09, 4)


def build_ribbon(led):
    """The thin LED band on the front of the club tier."""
    tier = TIERS[2]
    ts = loop_samples(-TH, TH, 1.0, 13.0)
    d, z = tier.row_d[0] - 0.30, tier.row_z[0]
    x, y, nx, ny = curve(ts)
    n = len(ts)
    fine_t, fine_s = arc_table(-TH, TH, d, 4000)
    u = fine_s[-1] - np.interp(ts, fine_t, fine_s)
    lo = np.stack([x + nx * d, y + ny * d, np.full(n, z - 0.92)], -1)
    hi = np.stack([x + nx * d, y + ny * d, np.full(n, z + 0.02)], -1)
    k = np.arange(n - 1)
    f = np.concatenate([np.stack([k, k + 1, k + 1 + n], -1), np.stack([k, k + 1 + n, k + n], -1)])
    led.add(np.concatenate([hi, lo]), f, np.concatenate([np.stack([u, np.zeros(n)], -1), np.stack([u, np.full(n, 0.94)], -1)]))


LAMP_D, LAMP_Z = 6.5, 41.9  # the floodlight bars
ROOF_IN, ROOF_OUT = 51.6, 51.0  # deck height at the opening and over the last row


def flood_aim(p):
    """Fanned out a little along the pitch, which lights it evenly up to the goal lines."""
    aim = np.array([p[0] * 1.3, p[1] * 0.05, 0.0]) - p
    return aim / np.linalg.norm(aim)


def build_roof(deck, steel, lights):
    ts = loop_samples(-TH, TH, 1.0, 13.0)
    # Deck, seen from below, and its upper skin
    sweep(deck, ts, [(OPEN_D, ROOF_IN), (12, ROOF_IN + 0.5), (30, ROOF_IN + 0.3), (50, ROOF_OUT - 0.4), (55.5, ROOF_OUT - 1.6)], 1.2)
    sweep(deck, ts, [(OPEN_D, ROOF_IN), (OPEN_D, ROOF_IN + 1.7)], 2, flip=True)

    # The ring truss round the opening: two planes of chords and zigzags
    fine_t, fine_s = arc_table(-TH, TH, OPEN_D, 6000)
    n = 132
    tt = np.interp(np.arange(n) * fine_s[-1] / n, fine_s, fine_t)
    zt, zb = ROOF_IN - 0.25, ROOF_IN - 4.1
    dense = loop_samples(-TH, TH, 1.0, 8.0)[:-1]
    for d in (OPEN_D + 0.3, OPEN_D + 3.9):
        steel.tubes_along(at(dense, d, zt), 0.21, 8, True)
        steel.tubes_along(at(dense, d, zb), 0.24, 8, True)
        top, bot = at(tt, d, zt), at(tt, d, zb)
        for i in range(n):
            j = (i + 1) % n
            if i % 2 == 0:
                steel.tube(bot[i], top[j], 0.105, 6)
            else:
                steel.tube(top[i], bot[j], 0.105, 6)
            if i % 2 == 0:
                steel.tube(bot[i], top[i], 0.075, 5)
    a, b = at(tt, OPEN_D + 0.3, zb), at(tt, OPEN_D + 3.9, zb)
    for i in range(0, n, 2):
        steel.tube(a[i], b[i], 0.09, 5)
        steel.tube(a[i], b[(i + 2) % n], 0.07, 5)

    # Radial trusses from the ring out over the stands
    fine_t, fine_s = arc_table(-TH, TH, 30, 6000)
    m = 56
    for t in np.interp((np.arange(m) + 0.5) * fine_s[-1] / m, fine_s, fine_t):
        ds = np.linspace(OPEN_D + 3.9, 53, 13)
        up = [at(np.array([t]), d, ROOF_IN - 0.15 - (0.9 if d > 45 else 0))[0] for d in ds]
        lo = [at(np.array([t]), d, ROOF_IN - 3.9 + 2.2 * max(0, (d - 26) / 27))[0] for d in ds]
        steel.tube(lo[0], lo[-1] if False else lo[6], 0.15, 6)
        steel.tube(lo[6], lo[-1], 0.15, 6)
        for i in range(12):
            steel.tube(lo[i], up[i + 1], 0.07, 5) if i % 2 == 0 else steel.tube(up[i], lo[i + 1], 0.07, 5)
    # Purlins
    for d in (8, 16, 24, 32, 40, 48):
        steel.tubes_along(at(dense, d, ROOF_IN - (0.35 if d < 45 else 1.0)), 0.09, 5, True)

    # Two of the moving roof's beams, parked near each end of the opening, and one tie each side
    for x0 in (-49.5, -44.5, 44.5, 49.5):
        w = B + OPEN_D - (0 if abs(x0) < SX else R0 + OPEN_D - math.sqrt(max((R0 + OPEN_D) ** 2 - (abs(x0) - SX) ** 2, 0)))
        ys = np.linspace(-w, w, 23)
        arch = ROOF_IN + 1.2 + 2.2 * (1 - (ys / w) ** 2)
        for off in (-0.55, 0.55):
            steel.tubes_along(np.stack([np.full(23, x0 + off), ys, arch], -1), 0.13, 6)
        low = np.stack([np.full(23, x0), ys, arch - 2.4], -1)
        steel.tubes_along(low, 0.15, 6)
        for i in range(22):
            for off in (-0.55, 0.55):
                hi0 = np.array([x0 + off, ys[i], arch[i]])
                hi1 = np.array([x0 + off, ys[i + 1], arch[i + 1]])
                steel.tube(low[i], hi1, 0.055, 5) if i % 2 else steel.tube(hi0, low[i + 1], 0.055, 5)

    # Floodlights: bars of lamps under the deck along both sides. There are none behind the goals:
    # they would blind the goalkeepers and shine on the back of the big end screens.
    lamps = []
    for d, step, span in ((LAMP_D, 1.45, 'all'),):
        ft, fs = arc_table(-TH, TH, d, 6000)
        k = int(fs[-1] // step)
        for t in np.interp((np.arange(k) + 0.5) * fs[-1] / k, fs, ft):
            u = abs(wrap_t(t))
            if T1 - 3 < u < T4 + 3:
                continue
            lamps.append(at(np.array([t]), d, LAMP_Z)[0])
    lamps = np.array(lamps)
    for p in lamps:
        aim = flood_aim(p)
        side = np.cross(aim, [0, 0, 1.0])
        lights.box(p, (0.62, 0.02, 0.42), side, np.cross(side, aim), skip=())
        steel.box(p - aim * 0.16, (0.74, 0.26, 0.54), side, np.cross(side, aim))
    for sign in (0, TH):  # the west side, then the east side
        bar = sign + np.array([-(T1 - 3), T1 - 3])
        for dz in (-0.42, 0.42):
            steel.tube(*at(bar, LAMP_D + 0.3, LAMP_Z + dz), 0.06, 5)
        for t in np.linspace(bar[0], bar[1], 17):
            p = at(np.array([t]), LAMP_D + 0.3, LAMP_Z - 0.42)[0]
            steel.tube(p, p + [0, 0, ROOF_IN - 3.9 - p[2]], 0.05, 5)
    return lamps


def build_shell(shell, wall):
    """The outside: a skin of long metal slats that bulges, then folds over as the roof."""
    ts = loop_samples_wrapped(-TH, TH, (), 1.5, 4.0)
    x, y, nx, ny = curve(ts)
    n = len(ts)
    u = np.abs(wrap_t(ts))
    wave = 0.5 + 0.5 * np.cos(2 * math.pi * (ts / TT * 2 + 0.15))
    east = 1 / (1 + np.exp(-(u - (T4 - 4)) / 3.0))
    prof = []
    count = 34
    for i in range(count + 1):
        k = i / count
        z = -1.0 + 53.0 * k ** 0.92
        bulge = 57.0 + 5.2 * math.sin(math.pi * min(1, k * 1.12) ** 0.85) - 5.5 * max(0, k - 0.8) / 0.2
        prof.append((bulge, z))
    k_f = np.arange(n - 1)
    f = np.concatenate([np.stack([k_f, k_f + 1 + n, k_f + 1], -1), np.stack([k_f, k_f + n, k_f + 1 + n], -1)])
    for i in range(3, count):
        (d0, z0), (d1, z1) = prof[i], prof[i + 1]
        open_ = 0.30 + 0.34 * wave * (1 - abs(2 * i / count - 1)) + 0.12 * east
        dz = (z1 - z0)
        lift = 0.0
        lo_d = d0 + 0.45
        lo = np.stack([x + nx * lo_d, y + ny * lo_d, np.full(n, z0 + lift)], -1)
        frac = 1 - open_ * (1 if i < count - 4 else 0.25)
        hi_d = d0 + (d1 - d0) * frac
        hi = np.stack([x + nx * hi_d, y + ny * hi_d, z0 + dz * frac], -1)
        along = np.cumsum(np.concatenate([[0], np.linalg.norm(np.diff(lo[:, :2], axis=0), axis=1)]))
        uv = np.concatenate([np.stack([along, np.zeros(n)], -1), np.stack([along, np.ones(n)], -1)])
        shell.add(np.concatenate([lo, hi]), f, uv)
        shell.add(np.concatenate([lo, hi]) - np.concatenate([np.stack([nx, ny, 0 * nx], -1)] * 2) * 0.03, f[:, ::-1], uv)
    # Roof top skin
    top = [(prof[-1][0], prof[-1][1]), (46, 53.6), (24, 54.4), (OPEN_D, 53.4)]
    for (d0, z0), (d1, z1) in zip(top[:-1], top[1:]):
        lo = np.stack([x + nx * d0, y + ny * d0, np.full(n, z0)], -1)
        hi = np.stack([x + nx * d1, y + ny * d1, np.full(n, z1)], -1)
        shell.add(np.concatenate([lo, hi]), f)
    # Dark core behind the slats
    core = [(55.2, -1.0), (55.2, 36.0)]
    lo = np.stack([x + nx * core[0][0], y + ny * core[0][0], np.full(n, core[0][1])], -1)
    hi = np.stack([x + nx * core[1][0], y + ny * core[1][0], np.full(n, core[1][1])], -1)
    wall.add(np.concatenate([lo, hi]), f)
    wall.add(np.concatenate([lo, hi]), f[:, ::-1])


TOP_LIGHTS = 48.7


def downlights():
    """Ceiling lights under the overhanging tiers: (position, heading outwards) for each."""
    out = []
    for tier in TIERS:
        if tier.ring in (0, 1, 3):
            continue
        d, z = tier.row_d[0] + 1.6, tier.row_z[0] - (1.15 if tier.ring in (2, 4) else 0.75)
        slope = (tier.back[1] - tier.row_z[0]) / (tier.back[0] - tier.row_d[0])
        z += slope * 1.1 - 0.10
        ft, fs = arc_table(tier.t0, tier.t1, d, 4000)
        n = int(fs[-1] // 8.5)
        for t in np.interp((np.arange(n) + 0.5) * fs[-1] / n, fs, ft):
            t = wrap_t(np.array([t]))
            _, _, nx, ny = curve(t)
            out.append((at(t, d, z)[0], np.array([nx[0], ny[0], 0.0])))
    # The highest rings have only the roof above them, so theirs hang from it
    for tier in TIERS:
        if tier.ring == 7 or (tier.ring == 6 and tier.t0 < 0):
            d = tier.row_d[0] + 1.8
            ft, fs = arc_table(tier.t0, tier.t1, d, 4000)
            n = int(fs[-1] // 8.5)
            for t in np.interp((np.arange(n) + 0.5) * fs[-1] / n, fs, ft):
                t = wrap_t(np.array([t]))
                _, _, nx, ny = curve(t)
                out.append((at(t, d, TOP_LIGHTS)[0], np.array([nx[0], ny[0], 0.0])))
    return out


def build_downlights(glow):
    for p, out in downlights():
        glow.box(p + [0, 0, 0.04], (1.3, 0.16, 0.05), (-out[1], out[0], 0))


def build_plaza(m):
    """Paving round the stadium, for the view from outside."""
    ts = loop_samples(-TH, TH, 2.0, 8.0)
    x, y, nx, ny = curve(ts)
    n = len(ts)
    rings = [54.0, 75, 110, 170, 280, 480]
    k = np.arange(n - 1)
    f = np.concatenate([np.stack([k, k + 1, k + 1 + n], -1), np.stack([k, k + 1 + n, k + n], -1)])[:, ::-1]
    for d0, d1 in zip(rings[:-1], rings[1:]):
        v = np.concatenate([np.stack([x + nx * d, y + ny * d, np.full(n, -1.0)], -1) for d in (d0, d1)])
        m.add(v, f, v[:, :2])


def build_fins(m):
    """Tall walls where the main stand meets the ends."""
    for t in (E0, -E0):
        x, y, nx, ny = [float(v[0]) for v in curve(np.array([t]))]
        right, out = np.array([-ny, nx, 0.0]), np.array([nx, ny, 0.0])
        base = np.array([x, y, 0.0])
        poly = [(26.6, 23.0), (26.6, 26.6), (33.8, 35.0), (40.4, 41.8), (48.6, 48.6), (55.0, 49.0), (55.0, 23.0)]
        for sgn in (1, -1):
            pts = [base + out * d + right * sgn * 0.3 + np.array([0, 0, z]) for d, z in poly]
            c = np.mean(pts, axis=0)
            n = len(pts)
            m.add_facing(pts + [c], [[i, (i + 1) % n, n] for i in range(n)], right * sgn)
        for (d0, z0), (d1, z1) in zip(poly[:5], poly[1:6]):
            q = [base + out * d0 + right * 0.3 + [0, 0, z0], base + out * d0 - right * 0.3 + [0, 0, z0],
                 base + out * d1 - right * 0.3 + [0, 0, z1], base + out * d1 + right * 0.3 + [0, 0, z1]]
            m.add_facing(q, [[0, 2, 1], [0, 3, 2]], out * (z0 - z1) + np.array([0, 0, d1 - d0]))


# ---------------------------------------------------------------- pitch side

PITCH = (105.0, 68.0)


def build_ground(pitch, surround):
    """The grass is one sheet (markings are drawn by the shader); the track round it is separate."""
    gx, gy = 57.0, 38.4
    nx_, ny_ = 58, 40
    xs, ys = np.linspace(-gx, gx, nx_), np.linspace(-gy, gy, ny_)
    vx, vy = np.meshgrid(xs, ys)
    v = np.stack([vx.ravel(), vy.ravel(), np.zeros(vx.size)], -1)
    i = np.arange((ny_ - 1) * nx_).reshape(ny_ - 1, nx_)[:, :-1].ravel()
    f = np.concatenate([np.stack([i, i + 1, i + nx_ + 1], -1), np.stack([i, i + nx_ + 1, i + nx_], -1)])
    uv = np.stack([(v[:, 0] + gx) / (2 * gx), (v[:, 1] + gy) / (2 * gy)], -1)
    pitch.add(v, f, v[:, :2], np.concatenate([uv, uv[:, 1:]], 1))

    ts = loop_samples(-TH, TH, 1.0, 5.0)
    x, y, nx, ny = curve(ts)
    n = len(ts)
    inner = np.stack([np.clip(x, -gx, gx), np.clip(y, -gy, gy), np.full(n, -0.012)], -1)
    # Straight down to the sheet's edge; corners reach its corner point
    outer = np.stack([x + nx * 0.3, y + ny * 0.3, np.full(n, -0.012)], -1)
    steps = 4
    k = np.arange(n - 1)
    for s in range(steps):
        a = inner + (outer - inner) * s / steps
        b = inner + (outer - inner) * (s + 1) / steps
        f = np.concatenate([np.stack([k, k + 1 + n, k + 1], -1), np.stack([k, k + n, k + 1 + n], -1)])
        uvs = np.concatenate([a[:, :2], b[:, :2]])
        surround.add(np.concatenate([a, b]), f, uvs)


def build_boards(led, back):
    """Advertising boards: both ends and the west touchline, facing the pitch."""
    h = 0.92
    runs = [((-51, -38.1), (51, -38.1)), ((56.7, -33), (56.7, 33)), ((-56.7, 33), (-56.7, -33)), ((51, 38.1), (20.5, 38.1)), ((-20.5, 38.1), (-51, 38.1))]
    u = 0.0
    for (x0, y0), (x1, y1) in runs:
        p, q = np.array([x0, y0, 0.03]), np.array([x1, y1, 0.03])
        length = np.linalg.norm(q - p)
        along = (q - p) / length
        inward = np.array([-along[1], along[0], 0])
        tilt = -inward * 0.12
        up = np.array([0, 0, h])
        a, b, c, d = p, q, q + up + tilt, p + up + tilt
        led.add([b, a, d, c], [[0, 1, 2], [0, 2, 3]], [[u, h], [u + length, h], [u + length, 0], [u, 0]])
        back.box((p + q) / 2 + up / 2 - inward * 0.16, (length, 0.14, h + 0.02), along)
        u += length


def build_goals(post, net):
    for sx in (1, -1):
        x0 = 52.5 * sx
        r = 0.06
        w, h, deep, deep_top = 7.32 / 2 + r, 2.44 + r, 2.3, 1.7
        for sy in (1, -1):
            post.tube([x0 + sx * r, sy * w, 0], [x0 + sx * r, sy * w, h], r, 12)
            post.tube([x0 + sx * (deep + 0.1), sy * w, 0], [x0 + sx * (deep_top + 0.1), sy * w, h], 0.025, 6)
        post.tube([x0 + sx * r, -w - r, h], [x0 + sx * r, w + r, h], r, 12)
        f0, f1 = x0 + sx * r, x0 + sx * deep
        t1 = x0 + sx * deep_top
        quads = [
            ([f1, -w, 0], [f1, w, 0], [t1, w, h - 0.1], [t1, -w, h - 0.1]),
            ([f0, -w, h], [f0, w, h], [t1, w, h - 0.1], [t1, -w, h - 0.1]),
            ([f0, w, 0], [f1, w, 0], [t1, w, h - 0.1], [f0, w, h]),
            ([f0, -w, 0], [f1, -w, 0], [t1, -w, h - 0.1], [f0, -w, h]),
        ]
        for a, b, c, d in quads:
            a, b, c, d = map(np.array, (a, b, c, d))
            lw, lh = np.linalg.norm(b - a), np.linalg.norm(d - a)
            net.add([a, b, c, d], [[0, 1, 2], [0, 2, 3]], [[0, 0], [lw, 0], [lw, lh], [0, lh]])
    for sx in (1, -1):
        for sy in (1, -1):
            post.tube([52.5 * sx, 34 * sy, 0], [52.5 * sx, 34 * sy, 1.5], 0.02, 6)


def build_dugouts(frame, glass, cushion, wall):
    y0 = 40.2
    for sx in (1, -1):
        cx, length = sx * 10.0, 11.0
        wall.box([cx, y0 + 2.0, -0.02], (length + 0.4, 3.6, 0.1))
        wall.box([cx, y0 + 3.7, 1.15], (length + 0.4, 0.15, 2.3))
        for e in (1, -1):
            frame.box([cx + e * (length / 2 + 0.1), y0 + 2.2, 1.15], (0.08, 3.0, 2.3))
        ys = np.linspace(y0 + 0.4, y0 + 3.7, 8)
        zs = 2.15 + 0.35 * np.sin(np.linspace(0.2, 1, 8) * math.pi / 2)
        for i in range(7):
            q = [[cx - length / 2, ys[i], zs[i]], [cx + length / 2, ys[i], zs[i]], [cx + length / 2, ys[i + 1], zs[i + 1]], [cx - length / 2, ys[i + 1], zs[i + 1]]]
            glass.add(q, [[0, 1, 2], [0, 2, 3]])
        for i in range(9):
            x = cx - length / 2 + i * length / 8
            for j in range(7):
                frame.tube([x, ys[j], zs[j]], [x, ys[j + 1], zs[j + 1]], 0.03, 5)
        for row, (yy, zz) in enumerate(((y0 + 1.6, 0.05), (y0 + 2.7, 0.35))):
            wall.box([cx, yy + 0.35, zz / 2], (length, 1.1, zz + 0.05))
            for i in range(14):
                x = cx - length / 2 + 0.55 + i * 0.76
                cushion.box([x, yy, zz + 0.42], (0.56, 0.56, 0.16))
                cushion.box([x, yy + 0.3, zz + 0.92], (0.56, 0.16, 1.0), up=(0, 0.18, 1))
    # Low wall and tunnel mouth between the benches
    wall.box([0, y0 + 2.9, 0.55], (8.6, 0.3, 1.2))
    # Presidential box plinth over the benches
    wall.box([0, B + 6.1, 2.2], (2 * DUGOUT, 0.25, 3.6))


def pitch_image(w=4096, dark=(0.040, 0.105, 0.020), light=(0.078, 0.170, 0.036)):
    """The grass as a picture, for Blender stills only (the web viewer draws it in a shader)."""
    gx, gy = 57.0, 38.4
    h = int(w * gy / gx)
    x, y = np.meshgrid((np.arange(w) + 0.5) / w * 2 * gx - gx, (np.arange(h) + 0.5) / h * 2 * gy - gy)
    band = np.floor((x + 52.5) / (105 / 20)) % 2
    band2 = np.floor((y + 34) / (68 / 12)) % 2
    k = np.where((np.abs(x) < 52.5) & (np.abs(y) < 34), band * 0.72 + band2 * 0.28, 0.45)
    rng = np.random.default_rng(3)
    grain = rng.normal(0, 0.13, (h, w))
    k = np.clip(k + grain, 0, 1)[..., None]
    col = np.array(dark) * (1 - k) + np.array(light) * k
    ax, ay = np.abs(x), np.abs(y)
    line = np.zeros_like(x, dtype=bool)
    hw = 0.06

    def seg(cond_axis, value, span):
        return (np.abs(cond_axis - value) < hw) & span

    line |= seg(ax, 52.5 - hw, ay < 34) | seg(ay, 34 - hw, ax < 52.5) | seg(ax, 0, ay < 34)
    r = np.hypot(x, y)
    line |= np.abs(r - 9.15) < hw
    line |= r < 0.13
    line |= seg(ax, 36.0, ay < 20.16) | seg(ay, 20.16, (ax > 36) & (ax < 52.5))
    line |= seg(ax, 47.0, ay < 9.16) | seg(ay, 9.16, (ax > 47) & (ax < 52.5))
    spot = np.hypot(ax - 41.5, y)
    line |= spot < 0.13
    line |= (np.abs(spot - 9.15) < hw) & (ax < 36)
    line |= (np.abs(np.hypot(ax - 52.5, ay - 34) - 1.0) < hw) & (ax < 52.5) & (ay < 34)
    col[line] = (0.72, 0.74, 0.70)
    return col.astype(np.float32)


# ---------------------------------------------------------------- the seat

def seat_mesh(level):
    """One seat, facing -n (towards the pitch). Local axes: x along the row, y backwards, z up.

    Returns vertices, triangles, normals-friendly part ids and six light weights per vertex:
    back rest front (top, bottom), pan (rear, front), back rest rear (top, bottom).
    """
    v, f, w, part = [], [], [], []

    def add(verts, faces, weights, pid):
        base = len(v)
        v.extend(verts)
        f.extend([[a + base for a in q] for q in faces])
        w.extend(weights)
        part.extend([pid] * len(verts))

    if level == 2:
        def quad(p, ww, pid):
            add(p, [[0, 1, 2], [0, 2, 3]], ww, pid)
        x = 0.225
        quad([(-x, -0.005, 0.44), (x, -0.005, 0.44), (x, 0.085, 0.86), (-x, 0.085, 0.86)],
             [(0, 1, 0, 0, 0, 0)] * 2 + [(1, 0, 0, 0, 0, 0)] * 2, 0)
        quad([(-x, -0.41, 0.45), (x, -0.41, 0.45), (x, 0.0, 0.42), (-x, 0.0, 0.42)],
             [(0, 0, 0, 1, 0, 0)] * 2 + [(0, 0, 1, 0, 0, 0)] * 2, 0)
        quad([(x, 0.05, 0.36), (-x, 0.05, 0.36), (-x, 0.115, 0.86), (x, 0.115, 0.86)],
             [(0, 0, 0, 0, 0, 1)] * 2 + [(0, 0, 0, 0, 1, 0)] * 2, 0)
        quad([(-x, -0.40, 0.36), (x, -0.40, 0.36), (x, -0.41, 0.45), (-x, -0.41, 0.45)],
             [(0, 0, 0, 0.55, 0, 0)] * 4, 0)
        return finish(v, f, w, part)

    nx, ny = (15, 13) if level == 0 else (6, 5)

    def sheet(fn, wfn, pid, thick, nrm_sign):
        """A thin rounded shell: front sheet, back sheet and a rim."""
        grid, back = [], []
        for j in range(ny):
            for i in range(nx):
                a, b = i / (nx - 1) * 2 - 1, j / (ny - 1)
                p, q = fn(a, b)
                grid.append(p)
                back.append(q)
        faces = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                k = j * nx + i
                faces.append([k, k + 1, k + nx + 1])
                faces.append([k, k + nx + 1, k + nx])
        wf = [wfn(i / (nx - 1) * 2 - 1, j / (ny - 1), False) for j in range(ny) for i in range(nx)]
        wb = [wfn(i / (nx - 1) * 2 - 1, j / (ny - 1), True) for j in range(ny) for i in range(nx)]
        add(grid, faces, wf, pid)
        add(back, [q[::-1] for q in faces], wb, pid)
        loop = [i for i in range(nx)] + [j * nx + nx - 1 for j in range(1, ny)] + [(ny - 1) * nx + i for i in range(nx - 2, -1, -1)] + [j * nx for j in range(ny - 2, 0, -1)]
        m = len(loop)
        rim = [grid[i] for i in loop] + [back[i] for i in loop]
        rf = []
        for i in range(m):
            j = (i + 1) % m
            rf += [[i, i + m, j], [j, i + m, j + m]]
        add(rim, rf, [wf[i] for i in loop] + [wb[i] for i in loop], pid)

    def round_x(a, b, half, corner):
        """Pull the side edges in near the top and bottom, for rounded corners."""
        e = min(b, 1 - b) * 2
        k = 1 - corner * (1 - min(1, e / 0.42)) ** 2.4
        return a * half * k

    def rest(a, b):
        x = round_x(a, b, 0.226, 0.20)
        # The top edge falls away at the corners, and the wings flatten out towards it
        z = 0.405 + 0.465 * b - 0.045 * abs(a) ** 4 * b ** 5
        y = -0.012 + 0.085 * b + 0.028 * math.sin(b * math.pi) - 0.040 * (abs(a) ** 2.6) * (1 - 0.8 * b ** 4)
        y += -0.020 * math.exp(-((b - 0.30) / 0.2) ** 2) * (1 - a * a)
        th = 0.034 + 0.016 * (1 - abs(a) ** 4) * math.sin(min(1, b * 1.1 + 0.05) * math.pi) ** 0.5
        edge = min(1, min(1 - abs(a), min(b, 1 - b) * 2) / 0.12)
        soft = (1 - math.sqrt(max(0, 1 - (1 - edge) ** 2))) * 0.014
        return (x, y + soft, z), (x, y + th - soft, z + 0.004)

    def rest_w(a, b, behind):
        return (0, 0, 0, 0, b, 1 - b) if behind else (b, 1 - b, 0, 0, 0, 0)

    def pan(a, b):
        x = round_x(a, b, 0.224, 0.16)
        y = -0.43 + 0.425 * b
        z = 0.455 - 0.040 * b - 0.022 * math.sin(b * math.pi) * (1 - a * a) + 0.012 * abs(a) ** 3
        z -= 0.030 * max(0, 1 - b / 0.16) ** 2
        th = 0.052 + 0.02 * math.sin(b * math.pi)
        edge = min(1, min(1 - abs(a), min(b, 1 - b) * 2) / 0.14)
        soft = (1 - math.sqrt(max(0, 1 - (1 - edge) ** 2))) * 0.016
        return (x, y, z - soft), (x * 0.97, y + 0.008, z - th + soft)

    def pan_w(a, b, behind):
        dim = 0.30 if behind else 1.0
        return (0, 0, b * dim, (1 - b) * dim, 0, 0)

    sheet(rest, rest_w, 0, 0.04, 1)
    # The pan's grid runs front to back, so its upper sheet must face up
    sheet(pan, pan_w, 0, 0.05, 1)

    def box(c, s, weights, pid, bevel=0):
        cx, cy, cz = c
        hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
        faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, 0, 1), (1, 0, 0), (0, 1, 0))]
        for n, a, b in faces:
            for sg in (1, -1):
                o = np.array([cx, cy, cz]) + np.array(n) * [hx, hy, hz] * sg
                p, q = np.array(a) * [hx, hy, hz], np.array(b) * [hx, hy, hz]
                quad = [o - p - q, o + p - q, o + p + q, o - p + q]
                if sg < 0:
                    quad = quad[::-1]
                add([tuple(r) for r in quad], [[0, 1, 2], [0, 2, 3]], [weights] * 4, pid)

    low = (0, 0, 0, 0.35, 0, 0.25)
    # Steel bracket down to the tread, and the hinge bar
    box((-0.17, -0.06, 0.20), (0.035, 0.10, 0.40), low, 1)
    box((0.17, -0.06, 0.20), (0.035, 0.10, 0.40), low, 1)
    box((0, -0.02, 0.385), (0.44, 0.045, 0.045), low, 1)
    if level == 0:
        box((-0.17, -0.08, 0.008), (0.10, 0.20, 0.016), (0, 0, 0, 0.3, 0, 0), 1)
        box((0.17, -0.08, 0.008), (0.10, 0.20, 0.016), (0, 0, 0, 0.3, 0, 0), 1)
        # Number plate on the back rest's top edge
        box((0, 0.108, 0.80), (0.07, 0.006, 0.035), (0, 0, 0, 0, 0.9, 0.1), 2)
    return finish(v, f, w, part)


def finish(v, f, w, part):
    v = np.array(v, dtype=np.float64)
    f = np.array(f, dtype=np.int64)
    return v, f, np.array(w, dtype=np.float64), np.array(part, dtype=np.int64)


def smooth_normals(v, f, crease=None):
    """Area-weighted vertex normals."""
    e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    fn = np.cross(e1, e2)
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    ln = np.linalg.norm(n, axis=1)
    ln[ln < 1e-12] = 1
    return n / ln[:, None]


# ---------------------------------------------------------------- everything


def build_all():
    ATLAS.__init__()  # building twice must hand out the same strips
    names = {}

    def mesh(name, material, bake='vertex'):
        names[name] = Mesh(name, material, bake)
        return names[name]

    terrace = mesh('terrace', 'concrete', 'atlas')
    soffit = mesh('soffit', 'soffit', 'atlas')
    fascia = mesh('fascia', 'fascia', 'atlas')
    wall = mesh('boxes', 'panel', 'atlas')
    deck = mesh('deck', 'deck', 'atlas')
    steps = mesh('steps', 'concrete')
    nosing = mesh('nosing', 'nosing')
    vom = mesh('vom', 'concrete')
    dark = mesh('dark', 'dark')
    rail = mesh('rail', 'metal')
    glass = mesh('glass', 'glass', 'none')
    steel = mesh('steel', 'steel')
    casing = mesh('casing', 'black')
    shell = mesh('shell', 'slat')
    core = mesh('core', 'black')
    plaza = mesh('plaza', 'paving')
    pitch = mesh('pitch', 'grass', 'pitch')
    surround = mesh('surround', 'track')
    post = mesh('post', 'white')
    net = mesh('net', 'net', 'none')
    cushion = mesh('cushion', 'cushion')
    led = mesh('screen', 'led', 'none')
    ribbon = mesh('ribbon', 'led', 'none')
    boards = mesh('boards', 'led', 'none')
    lamp = mesh('lamps', 'lamp', 'none')
    glow = mesh('glow', 'glow', 'none')

    build_terraces(terrace, soffit, fascia)
    build_aisles(steps, nosing)
    build_voms(vom, dark, glow)
    build_rails(rail, glass)
    build_boxes(wall, glow, casing)
    build_screen(led, casing, steel)
    build_ribbon(ribbon)
    lamps = build_roof(deck, steel, lamp)
    build_shell(shell, core)
    build_hoops(rail)
    build_fins(vom)
    build_downlights(glow)
    build_plaza(plaza)
    build_ground(pitch, surround)
    build_boards(boards, casing)
    build_goals(post, net)
    build_dugouts(rail, glass, cushion, vom)
    vom.split(2.4)
    return names, lamps


if __name__ == '__main__':
    import time
    t = time.time()
    names, lamps = build_all()
    seats = build_seats()
    print('seats', len(seats), 'sections', len(SECTIONS), 'lamps', len(lamps), 'voms', len(VOMS), 'atlas rows', ATLAS.y, 'of', LM_H)
    for tier in TIERS:
        d, z = tier.back
        slope = math.degrees(math.atan2(tier.risers.mean(), tier.tread))
        print(f'  ring {tier.ring} {tier.name:10s} d {tier.d:5.1f}-{d:5.1f}  z {tier.z:5.1f}-{z:5.1f}  slope {slope:4.1f}')
    total = 0
    for m in names.values():
        v, f, _, _ = m.arrays()
        total += len(f)
        print(f'  {m.name:9s} {len(v):7d} v {len(f):7d} t  z {v[:, 2].min():6.1f}..{v[:, 2].max():5.1f}')
    print('triangles', total, 'hoops', len(aisle_rails()), 'seat tris', [len(seat_mesh(k)[1]) for k in range(3)], f'{time.time() - t:.1f}s')
