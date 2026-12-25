"""The separate lights that the viewer mixes into any time of day and weather.

Light adds up, so each source is traced once on its own: the stadium's own lamps and LEDs, the clear
sky of each time of day (with what the sun's light does after its first bounce) and one overcast sky.
The sun's direct light is not stored: the viewer draws those shadows itself, sharp and exact.
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SKY = os.environ.get('SKY', os.path.join(HERE, 'out', 'sky'))

# From the sky's physical units to what a camera set for that time would record
EXPOSURE = {'morning': 0.083, 'noon': 0.070, 'golden': 0.115, 'dusk': 4.2, 'night': 5.0, 'overcast': 0.070}
SETS = ('lamps', 'morning', 'noon', 'golden', 'dusk', 'overcast')


def air():
    with open(os.path.join(SKY, 'air.json')) as fh:
        return json.load(fh)


def sky(name):
    """Upper half of a rendered sky, rows from the horizon up, in viewer units."""
    a = np.fromfile(os.path.join(SKY, f'sky-{name}.bin'), dtype='<f4')
    h = int(round((a.size / 3 / 4) ** 0.5))
    return a.reshape(h, h * 4, 3) * EXPOSURE[name.split('-')[0]]


def shrink(a, h):
    k = a.shape[0] // h
    return a.reshape(h, k, h * 4, k, 3).mean((1, 3)) if k > 1 else a


def world(name):
    """The whole sphere for Blender: the sky, and dim ground below the horizon."""
    top = shrink(sky(name if name == 'overcast' else name + '-clear'), 256)
    # Bright specks near the sun would only add noise
    top = np.minimum(top, 12)
    ground = np.broadcast_to(top.mean((0, 1)) * 0.10, top.shape)
    return np.concatenate([ground, top]).astype(np.float32)


def sun(name):
    """(direction, irradiance facing it) in viewer units, or None when there is no sun."""
    if name not in ('morning', 'noon', 'golden'):
        return None
    a = air()[name]
    return a['dir'], [v * EXPOSURE[name] for v in a['sun']]
