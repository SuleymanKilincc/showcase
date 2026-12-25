"""The small things the viewer needs besides the light bake:
the light list, reflection panoramas from mid-pitch, and the seat's own soft shadows.

blender --background --factory-startup --python scripts/stadium/extras.py -- BAKE_DIR
"""

import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo  # noqa: E402
import looks  # noqa: E402
import scene as S  # noqa: E402

out = os.path.abspath(sys.argv[sys.argv.index('--') + 1])
os.makedirs(out, exist_ok=True)
t0 = time.time()


def seat_ao():
    """Light from a plain white sky on one seat among its neighbours, against each zone's average."""
    res = {}
    for level in (0, 1):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        S.use_gpu(scene)
        scene.cycles.samples = 512
        world = bpy.data.worlds.new('white')
        world.use_nodes = True
        world.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1)
        scene.world = world
        mats = S.make_materials(True)
        v, f, w, part = geo.seat_mesh(level)
        rise, tread = 0.5, 0.8
        rows = np.array([[i * geo.SEAT, j * tread, j * rise, 0, 1, 0, 0, 0] for j in (-1, 0, 1) for i in (-2, -1, 0, 1, 2) if (i, j) != (0, 0)], dtype=float)
        # heading (0, 1): right = (-1, 0), back = (0, 1)
        S.seat_cloud(rows, 1, mats['seat'], 'others')
        me = geo.Mesh('steps', 'concrete')
        for j in (-2, -1, 0, 1, 2):
            me.box((0, j * tread + tread * 0.38 - tread / 2, j * rise - 1), (6, tread, 2))
        sv, sf, _, _ = me.arrays()
        S.to_object('steps', sv, sf, mats['concrete'])
        one = np.array([[0, 0, 0, 0, 1, 0, 0, 0]], dtype=float)
        body = S.seat_cloud(one, level, mats['seat'], 'body')
        f = f[:, ::-1]  # placed in the world, the winding turns over (see seat_cloud)
        p = S.realise(one, v)[0][f]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        c = p.mean(1, keepdims=True)
        q = c + (p - c) * 0.8 + n[:, None] * 0.003
        ob = S.to_object('probe', q.reshape(-1, 3), np.arange(len(f) * 3).reshape(-1, 3), mats['white'])
        for flag in ('visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_shadow'):
            setattr(ob, flag, False)
        attr = ob.data.color_attributes.new('light', 'FLOAT_COLOR', 'POINT')
        ob.data.color_attributes.active_color = attr
        for o in bpy.context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        scene.render.bake.use_pass_color = False
        bpy.ops.object.bake(type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT'}, target='VERTEX_COLORS')
        px = np.empty(len(q) * 3 * 4, dtype=np.float32)
        ob.data.color_attributes['light'].data.foreach_get('color', px)
        lum = px.reshape(-1, 4)[:, :3].mean(1)
        key = np.round(v * 2e4).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()[f.ravel()]
        total, count = np.zeros(inv.max() + 1), np.zeros(inv.max() + 1)
        np.add.at(total, inv, lum)
        np.add.at(count, inv, 1)
        full = np.zeros(len(v))
        full[f.ravel()] = (total / np.maximum(count, 1))[inv]
        # Weigh each zone's average by the area of the faces round its vertices
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        va = np.zeros(len(v))
        np.add.at(va, f.ravel(), np.repeat(area, 3))
        zone = (w * va[:, None] * full[:, None]).sum(0) / np.maximum((w * va[:, None]).sum(0), 1e-9)
        mean = (w * zone).sum(1) / np.maximum(w.sum(1), 1e-6)
        res[f'l{level}'] = np.clip(full / np.maximum(mean, 1e-4), 0, 2)
        print(f'seat shadows level {level}: zones {zone.round(3)} range {res[f"l{level}"].min():.2f}-{res[f"l{level}"].max():.2f}', flush=True)
    np.savez(os.path.join(out, 'seat_ao.npz'), **res)


seat_ao()

b = S.build(for_bake=False)
lights = [[*[round(float(x), 3) for x in (*p, *a)], round(w, 1), round(float(ang), 4), size, *col] for p, a, w, ang, size, col in b['lights']]
suns = {n: {'dir': d, 'light': [round(v, 4) for v in e]} for n in looks.SETS for d, e in [looks.sun(n) or (None, None)] if d}
with open(os.path.join(out, 'lights.json'), 'w') as fh:
    json.dump({'lights': lights, 'albedo': S.ALBEDO, 'emit': S.EMIT, 'suns': suns}, fh)

# What the bowl looks like from mid-pitch under each light, for reflections
for light in looks.SETS:
    b = S.build(for_bake=False, light=light)
    scene = b['scene']
    cam = bpy.data.cameras.new('env')
    cam.type = 'PANO'
    cam.panorama_type = 'EQUIRECTANGULAR'
    ob = bpy.data.objects.new('env', cam)
    scene.collection.objects.link(ob)
    ob.location = (0, 0, 14)
    ob.rotation_euler = (np.pi / 2, 0, -np.pi / 2)  # looks along +x, z up, as the sky does
    scene.camera = ob
    scene.render.resolution_x, scene.render.resolution_y = 1024, 512
    scene.cycles.samples = 192
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_depth = '32'
    folder = os.path.join(out, light)
    os.makedirs(folder, exist_ok=True)
    scene.render.filepath = os.path.join(folder, 'env.exr')
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(os.path.join(folder, 'env.exr'))
    px = np.empty(1024 * 512 * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    np.save(os.path.join(folder, 'env.npy'), px.reshape(512, 1024, 4)[..., :3])
    print(f'reflections {light} done {time.time() - t0:.1f}s', flush=True)
