"""Clear skies for the five times of day, from Blender's physical sky (multiple scattering).

blender --background --factory-startup --python scripts/stadium/sky_air.py -- SKY_DIR

Writes one panorama per time (air-NAME.npy, linear light, sun disc left out) and air.json with the
direction of the sun and the light it sends, all in the same physical units (looks.py scales them to
what a camera would make of each time).
"""

import json
import math
import os
import sys

import bpy
import numpy as np

out = os.path.abspath(sys.argv[sys.argv.index('--') + 1])
os.makedirs(out, exist_ok=True)

# name: (azimuth from north in degrees, elevation, elevation that colours the air)
# Early summer in Madrid. The golden hour sun stands high enough to reach over the west roof into the
# upper east stand, but wears the colours of a lower one. Dusk is a few minutes after sunset.
TIMES = {
    'morning': (108, 41, 38),
    'noon': (198, 62, 62),
    'golden': (283, 16, 6),
    'dusk': (298, -4.5, -4.5),
}
W, H = 2048, 1024


def direction(az, el):
    """Blender's axes here: x south, y east, z up."""
    a, e = math.radians(az), math.radians(el)
    return np.array([-math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 1
scene.cycles.use_denoising = False
scene.render.image_settings.file_format = 'OPEN_EXR'
scene.render.image_settings.color_depth = '32'
scene.view_settings.view_transform = 'Raw'
world = bpy.data.worlds.new('sky')
scene.world = world
nt = world.node_tree
nt.nodes.clear()
sky = nt.nodes.new('ShaderNodeTexSky')
bg = nt.nodes.new('ShaderNodeBackground')
o = nt.nodes.new('ShaderNodeOutputWorld')
nt.links.new(sky.outputs[0], bg.inputs[0])
nt.links.new(bg.outputs[0], o.inputs[0])
sky.sky_type = 'MULTIPLE_SCATTERING'
sky.altitude = 650
sky.air_density, sky.aerosol_density, sky.ozone_density = 1.0, 0.9, 1.0

cam = bpy.data.cameras.new('cam')
ob = bpy.data.objects.new('cam', cam)
scene.collection.objects.link(ob)
scene.camera = ob


def shoot(w, h):
    scene.render.resolution_x, scene.render.resolution_y = w, h
    path = os.path.join(out, 'tmp.exr')
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    os.remove(path)
    return px.reshape(h, w, 4)[..., :3]


def pano():
    cam.type = 'PANO'
    cam.panorama_type = 'EQUIRECTANGULAR'
    ob.rotation_euler = (math.pi / 2, 0, -math.pi / 2)  # looks along +x, as the viewer's skies do
    return shoot(W, H)


def aim(v, degrees):
    from mathutils import Vector
    cam.type = 'PERSP'
    cam.angle = math.radians(degrees)
    ob.rotation_euler = Vector(v).to_track_quat('-Z', 'Y').to_euler()


meta = {}
for name, (az, el, tone) in TIMES.items():
    d = direction(az, el)
    sky.sun_elevation = math.radians(tone)
    sky.sun_rotation = math.atan2(d[0], d[1])  # turns clockwise from +y
    sky.sun_disc = False
    p = pano()
    # Check that the glow is where the sun should be
    j, i = np.unravel_index(np.argmax(p.mean(-1)), p.shape[:2])
    lon, lat = (0.5 - (i + 0.5) / W) * 2 * math.pi, (j + 0.5) / H * math.pi - math.pi / 2
    glow = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    sun = np.zeros(3)
    if el > 0:
        sky.sun_disc = True
        aim(direction(az, tone), 2)
        n = 400
        s = shoot(n, n)
        sky.sun_disc = False
        s0 = shoot(n, n)
        pixel = (2 * math.tan(math.radians(1)) / n) ** 2
        sun = ((s - s0) * pixel).sum((0, 1))  # irradiance on a surface that faces the sun
    lat = (np.arange(H) + 0.5) / H * math.pi - math.pi / 2
    weight = (np.sin(lat).clip(0) * np.cos(lat))[:, None, None] * (math.pi / H) * (2 * math.pi / W)
    level = (p * weight).sum((0, 1))  # irradiance on open ground from the sky
    np.save(os.path.join(out, f'air-{name}.npy'), p.astype(np.float32))
    meta[name] = {'dir': d.round(5).tolist(), 'sun': sun.tolist(), 'sky': level.tolist()}
    print(name, 'glow off by', round(math.degrees(math.acos(min(1, float(glow @ d)))), 1), 'deg; sun', sun.round(4), 'sky', level.round(4), flush=True)
with open(os.path.join(out, 'air.json'), 'w') as fh:
    json.dump(meta, fh)

# Night has no physical sky worth the name over a city: a dark blue dome above its own glow
lat = (np.arange(H) + 0.5) / H * math.pi - math.pi / 2
lon = (0.5 - (np.arange(W) + 0.5) / W) * 2 * math.pi
up = np.sin(lat).clip(0)[:, None, None]
low = np.exp(-up / 0.10)
glow = 1 + 0.35 * np.cos(lon - 2.2)[None, :, None] + 0.18 * np.cos(2 * lon + 0.7)[None, :, None]
night = np.array([0.0010, 0.0021, 0.0052]) + np.array([0.0060, 0.0062, 0.0085]) * np.exp(-up / 0.35) + np.array([0.030, 0.019, 0.012]) * low * glow
np.save(os.path.join(out, 'air-night.npy'), np.broadcast_to(night, (H, W, 3)).astype(np.float32))

# The cloud renderer reads plain floats
for name in (*TIMES, 'night'):
    np.load(os.path.join(out, f'air-{name}.npy')).astype('<f4').tofile(os.path.join(out, f'air-{name}.bin'))
