"""Path-traces the light falling on every surface and saves it as numpy arrays.

blender --background --factory-startup --python scripts/stadium/bake.py -- OUT_DIR LIGHT part [part ...]
LIGHT: one of looks.SETS, saved in its own folder; parts: atlas pitch verts seats   (SPP sets the
samples per point)

What is stored is the diffuse light divided by pi: multiply by the albedo to get the colour.
"""

import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo  # noqa: E402
import scene as S  # noqa: E402

args = sys.argv[sys.argv.index('--') + 1:]
light, parts = args[1], args[2:]
out = os.path.join(args[0], light)
os.makedirs(out, exist_ok=True)
SPP = int(os.environ.get('SPP', 64))

t0 = time.time()
b = S.build(for_bake=True, light=light)
scene, objs = b['scene'], b['objs']
scene.cycles.samples = SPP
scene.cycles.use_denoising = False
scene.cycles.use_adaptive_sampling = False
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 7
scene.cycles.sample_clamp_indirect = 12
scene.render.bake.use_pass_direct = True
scene.render.bake.use_pass_indirect = True
scene.render.bake.use_pass_color = False
print(f'built {time.time() - t0:.1f}s, {SPP} samples', flush=True)


def select(ob):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def bake(ob, target, part, **kw):
    select(ob)
    t = time.time()
    bpy.ops.object.bake(type='DIFFUSE', pass_filter=part, target=target, use_clear=False, **kw)
    print(f'baked {light} {ob.name} {time.time() - t:.1f}s', flush=True)


def passes():
    """Sky and lamps count whole. The sun counts only after its first bounce: the viewer adds the rest."""
    sun, background = b['sun'], scene.world.node_tree.nodes['Background'].inputs['Strength']
    if sun:
        sun.hide_render = True
    yield {'DIRECT', 'INDIRECT'}
    if sun:
        sun.hide_render = False
        background.default_value = 0
        yield {'INDIRECT'}
        background.default_value = 1


def to_image(names, w, h, file):
    np.save(os.path.join(out, file + '.npy'), sum(image_pass(names, w, h, file, part) for part in passes()))


def image_pass(names, w, h, file, part):
    img = bpy.data.images.new(file, w, h, float_buffer=True, alpha=True)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.zeros(w * h * 4, dtype=np.float32))
    for name in names:
        ob = objs[name]
        # Each object needs its own material copy with the image node active
        mat = ob.data.materials[0].copy()
        node = mat.node_tree.nodes.new('ShaderNodeTexImage')
        node.image = img
        mat.node_tree.nodes.active = node
        ob.data.materials[0] = mat
        bake(ob, 'IMAGE_TEXTURES', part, margin=2, margin_type='EXTEND')
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def to_verts(ob):
    me = ob.data
    attr = me.color_attributes.new('light', 'FLOAT_COLOR', 'POINT')
    me.color_attributes.active_color = attr
    me.color_attributes.render_color_index = me.color_attributes.active_color_index
    total = 0
    for part in passes():
        bake(ob, 'VERTEX_COLORS', part)
        px = np.empty(len(me.vertices) * 4, dtype=np.float32)
        me.color_attributes['light'].data.foreach_get('color', px)
        total = total + px.reshape(-1, 4)[:, :3]
    return total


def ghost(ob):
    """Receives light without blocking any. (Hidden from every kind of ray it would be dropped
    from the scene, so it stays visible to the camera, which a bake never uses.)"""
    for flag in ('visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_shadow', 'visible_volume_scatter'):
        setattr(ob, flag, False)


def light_at_corners(name):
    """Light per vertex, sampled a little inside each triangle and just off its surface. Beam ends
    and step feet are buried in other parts, so sampling exactly there would give black."""
    v, f, _, _ = b['meshes'][name].arrays()
    f = S.cull(v, f)
    p = v[f]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    c = p.mean(1, keepdims=True)
    q = c + (p - c) * 0.80 + n[:, None] * 0.004
    ob = S.to_object(name + '_light', q.reshape(-1, 3), np.arange(len(f) * 3).reshape(-1, 3), b['mats']['white'])
    ghost(ob)
    light = to_verts(ob)
    bpy.data.objects.remove(ob)
    w = np.where(light.max(1) > 1e-4, 1.0, 0.12)
    total, weight = np.zeros((len(v), 3)), np.zeros(len(v))
    idx = f.ravel()
    np.add.at(total, idx, light * w[:, None])
    np.add.at(weight, idx, w)
    return (total / np.maximum(weight, 1e-6)[:, None]).astype(np.float32)


if 'atlas' in parts:
    to_image([n for n, m in b['meshes'].items() if m.bake == 'atlas'], geo.LM_W, geo.LM_H, 'atlas')
if 'pitch' in parts:
    to_image(['pitch'], 1024, 690, 'pitch')
if 'verts' in parts:
    res = {n: light_at_corners(n) for n, m in b['meshes'].items() if m.bake == 'vertex'}
    np.savez(os.path.join(out, 'verts.npz'), **res)
if 'seats' in parts:
    # Small patches floating just off each seat's faces. They receive light but never block it.
    v, f, w, _ = geo.seat_mesh(2)
    v, f = v[:12].copy(), f[:6, ::-1]
    for q in range(3):
        p = v[q * 4:q * 4 + 4]
        n = np.cross(p[1] - p[0], p[3] - p[0])
        n /= np.linalg.norm(n)
        c = p.mean(0)
        v[q * 4:q * 4 + 4] = c + (p - c) * 0.82 + n * 0.012
    seats = b['seats']
    vv = S.realise(seats, v)
    ff = (f[None] + (np.arange(len(seats)) * 12)[:, None, None]).reshape(-1, 3)
    ob = S.to_object('seat_light', vv.reshape(-1, 3), ff, b['mats']['white'])
    ghost(ob)
    c = to_verts(ob).reshape(len(seats), 12, 3)
    # Six zones, as in geo.seat_mesh: rest front top/bottom, pan rear/front, rest rear top/bottom
    zones = np.stack([c[:, 2:4].mean(1), c[:, 0:2].mean(1), c[:, 6:8].mean(1), c[:, 4:6].mean(1), c[:, 10:12].mean(1), c[:, 8:10].mean(1)], 1)
    np.save(os.path.join(out, 'seats.npy'), zones.astype(np.float32))
    print('seat light', zones.mean((0, 2)), 'max', zones.max(), 'black', float((zones.max(2) <= 0).mean()))
print(f'done {time.time() - t0:.1f}s', flush=True)
