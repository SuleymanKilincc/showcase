"""Makes the close-up pictures of the materials. Every one tiles, and none is a photograph.

Runs in Blender, because the grass is real blades that Cycles looks down on:
  blender --background --factory-startup --python scripts/stadium/textures.py -- OUT_DIR

grass.webp     2.4 m of turf from above. Colour against its own average, a quarter is 1.
turf.webp      20 m of pitch: red mottling, green drier patches, blue scuffs. A half is the average.
concrete.webp  1.6 m of concrete: normal in red and green, tone in blue.
wear.webp      red water streaks and green dirt over 4 m, blue scratches over half a metre.
"""

import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export import dither, write_image  # noqa: E402

GRASS, GRASS_TILE = 2048, 2.4


def field(n, rng, power, lo, hi, stretch=1.0):
    """Noise that tiles, with waves between lo and hi per tile. stretch > 1 draws it out along y."""
    fy = np.fft.fftfreq(n)[:, None] * n * stretch
    fx = np.fft.fftfreq(n)[None, :] * n
    r = np.sqrt(fx * fx + fy * fy) + 1e-6
    amp = np.where((r >= lo) & (r <= hi), r ** -power, 0)
    f = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * amp).real
    return (f - f.mean()) / f.std()


def lines(n, rng, count, length, bend, along=None, spread=math.pi):
    """Fine strokes that wrap round the edges, 0..1."""
    img = np.zeros((n, n))
    for _ in range(count):
        size = length * n * rng.lognormal(0, 0.6)
        steps = int(size * 2) + 2
        angle = (rng.uniform(0, math.pi) if along is None else along) + rng.normal(0, spread)
        turn = angle + np.cumsum(rng.normal(0, bend, steps))
        x = rng.uniform(0, n) + np.cumsum(np.cos(turn)) * 0.5
        y = rng.uniform(0, n) + np.cumsum(np.sin(turn)) * 0.5
        ink = np.sin(np.linspace(0, math.pi, steps)) ** 0.5 * rng.uniform(0.25, 1) * 0.5
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        for ox in (0, 1):
            for oy in (0, 1):
                w = np.abs(1 - ox - (x - ix)) * np.abs(1 - oy - (y - iy))
                np.add.at(img, ((iy + oy) % n, (ix + ox) % n), ink * w)
    return np.clip(img, 0, 1)


def slope(height, k):
    return (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * k, (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * k


def concrete(n=1024):
    rng = np.random.default_rng(5)
    cloudy, blotch = field(n, rng, 1.7, 1, 60), field(n, rng, 1.2, 5, 90)
    grain, fine = field(n, rng, 0.5, 40, 260), field(n, rng, 0.0, 170, 512)
    pits = np.clip(field(n, rng, 0.7, 40, 220) - 2.3, 0, 1.6)
    stones = np.clip(field(n, rng, 0.2, 60, 150) - 1.1, 0, 1)
    trowel = lines(n, rng, 260, 0.16, 0.004)
    height = grain * 0.30 + fine * 0.16 + stones * 0.5 - pits * 2.0 - trowel * 0.5
    tone = 0.5 + cloudy * 0.075 + blotch * 0.05 + grain * 0.04 + fine * 0.03 + stones * 0.07 - pits * 0.24 + trowel * 0.05
    gx, gy = slope(height, 0.17)
    return np.clip(np.stack([gx * 0.5 + 0.5, gy * 0.5 + 0.5, tone], -1), 0, 1)


def wear(n=1024):
    rng = np.random.default_rng(11)
    # Water runs down (y) and leaves pale and dark trails
    streaks = 0.5 + 0.13 * field(n, rng, 0.9, 6, 200, 16) * (1 + 0.5 * field(n, rng, 1.5, 1, 8))
    dirt = np.clip(0.5 + 0.13 * field(n, rng, 1.6, 2, 200) + 0.10 * np.clip(field(n, rng, 1.0, 12, 120) - 1.2, 0, 2), 0, 1)
    scratches = 0.5 + 0.055 * field(n, rng, 0.0, 200, 512) + 0.05 * field(n, rng, 1.4, 2, 60)
    scratches += 0.34 * lines(n, rng, 420, 0.07, 0.01) - 0.25 * lines(n, rng, 120, 0.03, 0.02)
    return np.clip(np.stack([streaks, dirt, scratches], -1), 0, 1)


def turf(n=1024):
    rng = np.random.default_rng(23)
    # Clumps, drawn out a little along the mower's path (y), over slow changes from metre to metre
    mottle = 0.5 + 0.085 * field(n, rng, 0.7, 40, 420, 1.4) + 0.075 * field(n, rng, 1.1, 8, 90, 1.3) + 0.05 * field(n, rng, 1.6, 2, 12)
    # The mower's cutting width: a trail every 80 cm
    x = np.arange(n) / n * 25
    trail = np.abs(x - np.round(x))
    mottle -= 0.05 * np.exp(-(trail / 0.07) ** 2)[None, :] * (1 + 0.5 * field(n, rng, 1.2, 3, 60, 4))
    dry = 0.5 + 0.12 * field(n, rng, 1.3, 3, 160)
    scuffs = np.clip(field(n, rng, 0.4, 30, 130) - 2.5, 0, 1) * np.clip(field(n, rng, 1.6, 1, 10) + 0.2, 0, 1)
    scuffs = np.clip(scuffs * 1.6 + 0.5 * lines(n, rng, 70, 0.014, 0.03), 0, 1)
    return np.clip(np.stack([mottle, dry, scuffs], -1), 0, 1)


def grass():
    """A square of turf with every blade modelled, seen straight from above."""
    import bpy

    rng = np.random.default_rng(3)
    size = GRASS_TILE
    count = int(size * size * 46000)
    root = rng.uniform(-size / 2, size / 2, (count, 2))
    # Blades grow in tufts and lean the way the roller went
    tuft = np.stack([field(256, rng, 0.8, 12, 100), field(256, rng, 0.8, 12, 100), field(256, rng, 0.9, 6, 70)], -1)
    cell = (np.floor((root / size + 0.5) * 256).astype(int)) % 256
    lean = tuft[cell[:, 1], cell[:, 0]]
    angle = math.pi / 2 + rng.normal(0, 0.75, count) + lean[:, 0] * 0.35
    tall = np.clip(rng.normal(0.025, 0.005, count) * (1 + 0.14 * lean[:, 2]), 0.008, 0.045)
    bend = np.clip(rng.normal(0.62, 0.22, count) + 0.12 * lean[:, 1], 0.05, 1.25)
    width = rng.uniform(0.0011, 0.0019, count)
    # Those by the edge are repeated on the far side, so that the picture tiles
    keep = [(root, np.arange(count))]
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            if ox or oy:
                p = root + np.array([ox, oy]) * size
                near = np.all(np.abs(p) < size / 2 + 0.06, axis=1)
                keep.append((p[near], np.nonzero(near)[0]))
    root, which = np.concatenate([k[0] for k in keep]), np.concatenate([k[1] for k in keep])
    angle, tall, bend, width = angle[which], tall[which], bend[which], width[which]
    m = len(root)
    way = np.stack([np.cos(angle), np.sin(angle)], -1)
    side = np.stack([-way[:, 1], way[:, 0]], -1)
    levels, rings = np.array([0, 0.45, 0.8, 1.0]), []
    for t in levels:
        out = np.sin(bend * t) * tall * t
        z = np.cos(bend * t) * tall * t
        w = width * (1 - t ** 2.2) + 0.0001
        c = root + way * out[:, None]
        for s in (-1, 1):
            rings.append(np.column_stack([c + side * (w * s)[:, None], z]))
    verts = np.stack(rings, 1).reshape(-1, 3)
    one = np.array([[k * 2, k * 2 + 1, k * 2 + 3, k * 2 + 2] for k in range(3)])
    faces = (one[None] + (np.arange(m) * 8)[:, None, None]).reshape(-1, 4)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    mesh = bpy.data.meshes.new('blades')
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set('co', verts.astype(np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set('vertex_index', faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set('loop_start', np.arange(0, faces.size, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    # Fresh, yellowed and dead blades; paler at the foot
    kind = rng.random(count)[which]
    fresh = np.array([0.055, 0.125, 0.022]) * (0.75 + 0.5 * rng.random((count, 1))[which])
    old, dead = np.array([0.150, 0.170, 0.045]), np.array([0.26, 0.20, 0.10])
    colour = np.where(kind[:, None] < 0.86, fresh, np.where(kind[:, None] < 0.965, old, dead))
    paint = np.ones((len(verts), 4), np.float32)
    paint[:, :3] = np.repeat(colour, 8, 0) * np.tile(np.repeat([1.25, 1.0, 1.0, 0.95], 2), m)[:, None]
    layer = mesh.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT')
    layer.data.foreach_set('color', paint.ravel())
    blades = bpy.data.objects.new('blades', mesh)
    scene.collection.objects.link(blades)

    def material(name):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        tree = mat.node_tree
        tree.nodes.clear()
        return mat, tree, tree.nodes.new('ShaderNodeOutputMaterial')

    mat, tree, out = material('blade')
    tint = tree.nodes.new('ShaderNodeVertexColor')
    tint.layer_name = 'tint'
    skin, glow, mix = (tree.nodes.new(k) for k in ('ShaderNodeBsdfPrincipled', 'ShaderNodeBsdfTranslucent', 'ShaderNodeMixShader'))
    skin.inputs['Roughness'].default_value = 0.42
    mix.inputs[0].default_value = 0.35
    for node, name in ((skin, 'Base Color'), (glow, 'Color')):
        tree.links.new(tint.outputs['Color'], node.inputs[name])
    tree.links.new(skin.outputs[0], mix.inputs[1])
    tree.links.new(glow.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs[0])
    mesh.materials.append(mat)

    bpy.ops.mesh.primitive_plane_add(size=size * 1.5)
    mat, tree, out = material('soil')
    soil = tree.nodes.new('ShaderNodeBsdfDiffuse')
    soil.inputs[0].default_value = (0.045, 0.036, 0.022, 1)
    tree.links.new(soil.outputs[0], out.inputs[0])
    bpy.context.object.data.materials.append(mat)

    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy, sun.data.angle = 2.2, 0.35
    sun.rotation_euler = (math.radians(-38), math.radians(14), 0)
    world = bpy.data.worlds.new('sky')
    world.use_nodes = True
    world.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1)
    scene.world = world
    eye = bpy.data.objects.new('eye', bpy.data.cameras.new('eye'))
    eye.data.type, eye.data.ortho_scale, eye.location = 'ORTHO', size, (0, 0, 2)
    for o in (sun, eye):
        scene.collection.objects.link(o)
    scene.camera = eye
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'OPTIX'
    scene.cycles.device = 'GPU'
    scene.cycles.samples = 96
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 6
    scene.render.resolution_x = scene.render.resolution_y = GRASS
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGB'
    path = os.path.join(tempfile.mkdtemp(), 'grass.exr')
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    px = np.empty(GRASS * GRASS * img.channels, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(GRASS, GRASS, -1)[::-1, :, :3].astype(np.float64)

    # Level out everything larger than a hand, or the eye finds the repeat
    f = np.fft.fftfreq(GRASS) * GRASS
    low = np.exp(-(f[:, None] ** 2 + f[None, :] ** 2) / (2 * 6.0 ** 2))
    lum = px.mean(-1)
    level = np.fft.ifft2(np.fft.fft2(lum) * low).real
    px /= level[..., None]
    px /= px.mean((0, 1))
    print('grass: spread', px.mean(-1).std().round(2), 'brightest', np.percentile(px, 99.5).round(2))
    return np.clip(px / 4, 0, 1)


if __name__ == '__main__':
    out = sys.argv[sys.argv.index('--') + 1]
    seen = grass()
    print('grass', write_image(os.path.join(out, 'grass.webp'), dither(seen), 84))
    small = seen.reshape(GRASS // 4, 4, GRASS // 4, 4, 3).mean((1, 3))
    print('grass-low', write_image(os.path.join(out, 'grass-low.webp'), dither(small), 84))
    for name, make, quality in (('turf', turf, 84), ('concrete', concrete, 86), ('wear', wear, 84)):
        print(name, write_image(os.path.join(out, name + '.webp'), dither(make()), quality))
