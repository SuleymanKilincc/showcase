"""Turns geo.py into a Blender scene: meshes, materials, lamps, sky and seat cameras."""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo  # noqa: E402
import looks  # noqa: E402

# Linear albedo of every material, shared with the web viewer through stadium.json
ALBEDO = {
    'concrete': (0.30, 0.305, 0.31),
    'step': (0.50, 0.50, 0.49),
    'nosing': (0.72, 0.72, 0.70),
    'soffit': (0.26, 0.265, 0.27),
    'fascia': (0.62, 0.63, 0.65),
    'panel': (0.42, 0.40, 0.37),
    'deck': (0.60, 0.61, 0.62),
    'steel': (0.68, 0.69, 0.70),
    'metal': (0.42, 0.43, 0.45),
    'black': (0.022, 0.023, 0.026),
    'dark': (0.05, 0.05, 0.055),
    'slat': (0.50, 0.51, 0.53),
    'paving': (0.13, 0.13, 0.135),
    'track': (0.035, 0.10, 0.24),
    'white': (0.80, 0.80, 0.80),
    'cushion': (0.03, 0.06, 0.16),
    'seat': (0.016, 0.040, 0.140),
    'grass': (0.052, 0.125, 0.026),
}
# Radiance of the glowing things
EMIT = {
    'led': (0.50, 0.62, 1.45),
    'ribbon': (0.35, 0.50, 1.7),
    'boards': (0.45, 0.6, 1.5),
    'lamp': (260.0, 262.0, 270.0),
    'glow': (9.0, 6.3, 3.5),
}
FLOOD_W = 18000.0  # each spot stands for three lamps
HOUSE_W = 3800.0
UP_W = 900.0
DOWN_W = 620.0
FLOOD_ANGLE, FLOOD_BLEND, FLOOD_SIZE = math.radians(104), 1.0, 0.35
HOUSE_ANGLE, HOUSE_SIZE = math.radians(140), 0.5
DOWN_ANGLE, DOWN_SIZE = math.radians(165), 0.12
FLOOD_COLOUR = (1.0, 0.985, 0.95)
HOUSE_COLOUR = (1.0, 0.95, 0.88)
DOWN_COLOUR = (1.0, 0.90, 0.76)


def use_gpu(scene):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'OPTIX'
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'GPU'


# ---------------------------------------------------------------- sky


def setup_world(scene, light):
    """The sky as seen from the stadium, or plain darkness for the lamps on their own."""
    if light == 'lamps':
        col = np.zeros((8, 16, 3), dtype=np.float32)
    else:
        col = looks.world(light)
    h, w, _ = col.shape
    img = bpy.data.images.new('sky', w, h, float_buffer=True, is_data=False)
    img.colorspace_settings.name = 'Linear Rec.709'
    px = np.ones((h, w, 4), dtype=np.float32)
    px[..., :3] = col
    img.pixels.foreach_set(px.ravel())
    img.pack()
    world = bpy.data.worlds.new('sky')
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    tex = nt.nodes.new('ShaderNodeTexEnvironment')
    tex.image = img
    bg.inputs['Strength'].default_value = 1
    nt.links.new(tex.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])
    return img


# ---------------------------------------------------------------- materials


def new_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    out = m.node_tree.nodes.new('ShaderNodeOutputMaterial')
    return m, m.node_tree, out


def emission(name, colour):
    m, nt, out = new_material(name)
    e = nt.nodes.new('ShaderNodeEmission')
    top = max(colour)
    e.inputs['Color'].default_value = (*[c / top for c in colour], 1)
    e.inputs['Strength'].default_value = top
    nt.links.new(e.outputs[0], out.inputs['Surface'])
    return m


def make_materials(for_bake, powered=True):
    mats = {}
    look = {  # roughness, metallic
        'concrete': (0.85, 0), 'step': (0.8, 0), 'nosing': (0.6, 0), 'soffit': (0.9, 0), 'fascia': (0.45, 0),
        'panel': (0.6, 0), 'deck': (0.6, 0), 'steel': (0.42, 0), 'metal': (0.32, 1), 'black': (0.4, 0),
        'dark': (0.8, 0), 'paving': (0.75, 0), 'slat': (0.32, 1), 'track': (0.7, 0), 'white': (0.35, 0), 'cushion': (0.5, 0),
        'seat': (0.36, 0), 'grass': (0.8, 0),
    }
    for name, (rough, metal) in look.items():
        m, nt, out = new_material(name)
        col = (*ALBEDO[name], 1)
        if for_bake:
            b = nt.nodes.new('ShaderNodeBsdfDiffuse')
            b.inputs['Color'].default_value = col
        else:
            b = nt.nodes.new('ShaderNodeBsdfPrincipled')
            b.inputs['Base Color'].default_value = col
            b.inputs['Roughness'].default_value = rough
            b.inputs['Metallic'].default_value = metal
            if name in ('concrete', 'step', 'soffit'):
                n = nt.nodes.new('ShaderNodeTexNoise')
                n.inputs['Scale'].default_value = 0.35
                n.inputs['Detail'].default_value = 9
                r = nt.nodes.new('ShaderNodeMapRange')
                r.inputs['To Min'].default_value, r.inputs['To Max'].default_value = 0.72, 1.22
                mix = nt.nodes.new('ShaderNodeVectorMath')
                mix.operation = 'SCALE'
                mix.inputs[0].default_value = col[:3]
                geo_n = nt.nodes.new('ShaderNodeNewGeometry')
                nt.links.new(geo_n.outputs['Position'], n.inputs['Vector'])
                nt.links.new(n.outputs[0], r.inputs['Value'])
                nt.links.new(r.outputs[0], mix.inputs['Scale'])
                nt.links.new(mix.outputs[0], b.inputs['Base Color'])
            if name == 'grass':
                px = geo.pitch_image()
                gi = bpy.data.images.new('grass', px.shape[1], px.shape[0], float_buffer=True)
                gi.colorspace_settings.name = 'Linear Rec.709'
                buf = np.ones((*px.shape[:2], 4), dtype=np.float32)
                buf[..., :3] = px
                gi.pixels.foreach_set(buf.ravel())
                tx = nt.nodes.new('ShaderNodeTexImage')
                tx.image = gi
                nt.links.new(tx.outputs['Color'], b.inputs['Base Color'])
        nt.links.new(b.outputs[0], out.inputs['Surface'])
        mats[name] = m
    for name in EMIT:
        mats[name] = emission(name, EMIT[name] if powered else (0.02, 0.02, 0.02) if name == 'lamp' else (1e-4, 1e-4, 1e-4))
    m, nt, out = new_material('glass')
    t = nt.nodes.new('ShaderNodeBsdfTransparent')
    if for_bake:
        nt.links.new(t.outputs[0], out.inputs['Surface'])
    else:
        g = nt.nodes.new('ShaderNodeBsdfGlossy')
        g.inputs['Roughness'].default_value = 0.02
        f = nt.nodes.new('ShaderNodeFresnel')
        mx = nt.nodes.new('ShaderNodeMixShader')
        t.inputs['Color'].default_value = (0.90, 0.94, 0.93, 1)
        nt.links.new(f.outputs[0], mx.inputs[0])
        nt.links.new(t.outputs[0], mx.inputs[1])
        nt.links.new(g.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs['Surface'])
    mats['glass'] = m
    m, nt, out = new_material('net')
    t = nt.nodes.new('ShaderNodeBsdfTransparent')
    d = nt.nodes.new('ShaderNodeBsdfDiffuse')
    d.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1)
    mx = nt.nodes.new('ShaderNodeMixShader')
    mx.inputs[0].default_value = 0.10
    nt.links.new(t.outputs[0], mx.inputs[1])
    nt.links.new(d.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs['Surface'])
    mats['net'] = m
    return mats


# ---------------------------------------------------------------- objects


def to_object(name, v, f, mat, smooth=False, lm=None, coll=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set('co', np.asarray(v, dtype=np.float32).ravel())
    me.loops.add(len(f) * 3)
    me.loops.foreach_set('vertex_index', np.asarray(f, dtype=np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start', np.arange(len(f), dtype=np.int32) * 3)
    me.update(calc_edges=True)
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(len(f), dtype=bool))
    else:
        me.shade_flat()
    if lm is not None:
        layer = me.uv_layers.new(name='bake')
        layer.data.foreach_set('uv', np.asarray(lm[:, :2], dtype=np.float32)[f.ravel()].ravel())
    if mat:
        me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def cull(v, f):
    """Drop triangles with no area (they upset the bake)."""
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    return f[a > 1e-9]


SMOOTH = {'rail', 'steel', 'post'}
MATERIAL_OF = {'steps': 'step', 'ribbon': 'ribbon', 'boards': 'boards'}


def seat_matrix_arrays(seats):
    """right, back (away from the pitch) for each seat"""
    nx, ny = seats[:, 3], seats[:, 4]
    right = np.stack([-ny, nx], -1)
    back = np.stack([nx, ny], -1)
    return right, back


def realise(seats, v):
    """Seat vertices placed for every seat: (seats, verts, 3)."""
    right, back = seat_matrix_arrays(seats)
    out = np.empty((len(seats), len(v), 3), dtype=np.float32)
    out[..., 0] = seats[:, 0:1] + right[:, 0:1] * v[None, :, 0] + back[:, 0:1] * v[None, :, 1]
    out[..., 1] = seats[:, 1:2] + right[:, 1:2] * v[None, :, 0] + back[:, 1:2] * v[None, :, 1]
    out[..., 2] = seats[:, 2:3] + v[None, :, 2]
    return out


def seat_cloud(seats, level, mat, name):
    v, f, _, _ = geo.seat_mesh(level)
    vv = realise(seats, v)
    f = f[:, ::-1]  # the seat's own axes (right, back, up) are left-handed, so the winding turns over
    ff = (f[None] + (np.arange(len(seats)) * len(v))[:, None, None]).reshape(-1, 3)
    return to_object(name, vv.reshape(-1, 3), ff, mat, smooth=level < 2)


def spot(name, p, aim, watts, angle, size, colour, coll):
    from mathutils import Vector
    light = bpy.data.lights.new(name, 'SPOT')
    light.energy = watts
    light.spot_size = angle
    light.spot_blend = 1.0
    light.shadow_soft_size = size
    light.color = colour
    ob = bpy.data.objects.new(name, light)
    ob.location = p
    ob.rotation_euler = Vector(aim).to_track_quat('-Z', 'Y').to_euler()
    coll.objects.link(ob)
    return ob


def flood_list(lamps):
    """Groups of three neighbouring lamps become one light: (position, unit aim, watts)."""
    out = []
    for i in range(0, len(lamps) - 2, 3):
        tri = lamps[i:i + 3]
        if np.linalg.norm(tri[0] - tri[2]) > 6:
            continue
        p = tri.mean(0)
        aim = geo.flood_aim(p)
        # Stronger towards the corners, from where the goalmouths get their light
        out.append((p + aim * 0.45, aim, FLOOD_W * (1 + 2 * (p[0] / 45) ** 2)))
    return out


def house_list():
    """Softer lights under the roof that fill the upper stands."""
    out = []
    ft, fs = geo.arc_table(-geo.TH, geo.TH, 22, 6000)
    n = 44
    for t in np.interp((np.arange(n) + 0.5) * fs[-1] / n, fs, ft):
        p = geo.at(np.array([t]), 22.0, geo.ROOF_IN - 4.6)[0]
        q = geo.at(np.array([t]), 38.0, 20.0)[0]
        aim = (q - p) / np.linalg.norm(q - p)
        out.append((p, aim))
    return out


def up_list():
    """Uplighters that wash the underside of the roof."""
    return [(p + np.array([0, 0, 0.25]), np.array([0, 0, 1.0])) for p, _ in house_list()]


def down_list():
    return [(p + np.array([0, 0, -0.08]), (np.array([0, 0, -1.0]) + out * 0.35) / math.hypot(1, 0.35)) for p, out in geo.downlights()]


def light_table(lamps):
    """Every light once, for Blender and for the web viewer's ray tracer:
    (position, aim, watts, cone angle, source radius, colour)"""
    rows = [(p, a, w, FLOOD_ANGLE, FLOOD_SIZE, FLOOD_COLOUR) for p, a, w in flood_list(lamps)]
    rows += [(p, a, HOUSE_W, HOUSE_ANGLE, HOUSE_SIZE, HOUSE_COLOUR) for p, a in house_list()]
    rows += [(p, a, UP_W, math.radians(170), 0.4, HOUSE_COLOUR) for p, a in up_list()]
    rows += [(p, a, DOWN_W, DOWN_ANGLE, DOWN_SIZE, DOWN_COLOUR) for p, a in down_list()]
    return rows


def sunlight(scene, light):
    from mathutils import Vector
    s = looks.sun(light)
    if s is None:
        return None
    d, power = s
    lamp = bpy.data.lights.new('sun', 'SUN')
    lamp.energy = max(power)
    lamp.color = [p / max(power) for p in power]
    lamp.angle = math.radians(0.53)
    ob = bpy.data.objects.new('sun', lamp)
    ob.rotation_euler = Vector(d).to_track_quat('Z', 'Y').to_euler()
    scene.collection.objects.link(ob)
    return ob


def build(for_bake=False, seat_level=2, near_level=0, eyes=(), light='lamps'):
    """The whole scene under one of the lights in looks.py. Returns everything the other steps need."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    use_gpu(scene)
    setup_world(scene, light)
    mats = make_materials(for_bake, light == 'lamps')
    meshes, lamps = geo.build_all()
    seats = geo.build_seats()
    objs = {}
    for name, m in meshes.items():
        v, f, uv, lm = m.arrays()
        f = cull(v, f)
        mat = mats.get(MATERIAL_OF.get(name, m.material))
        objs[name] = to_object(name, v, f, mat, name in SMOOTH, lm if m.bake in ('atlas', 'pitch') else None)
    # Seats: detailed ones close to the cameras, simple ones elsewhere
    dist = np.full(len(seats), 1e9)
    for e in eyes:
        dist = np.minimum(dist, np.linalg.norm(seats[:, :3] - np.asarray(e), axis=1))
    objs['seats'] = seat_cloud(seats[dist >= 28], seat_level, mats['seat'], 'seats')
    for tag, level, pick in (('seats_near', near_level, dist < 8), ('seats_mid', 1, (dist >= 8) & (dist < 28))):
        if pick.any():
            objs[tag] = seat_cloud(seats[pick], level, mats['seat'], tag)

    lights = bpy.data.collections.new('lights')
    scene.collection.children.link(lights)
    table = light_table(lamps)
    for i, (p, a, watts, angle, size, colour) in enumerate(table if light == 'lamps' else ()):
        spot(f'light{i}', p, a, watts, angle, size, colour, lights)
    # The lamp faces are only there to be seen; the spots do the lighting
    for name in ('lamps',):
        o = objs[name]
        o.visible_diffuse = o.visible_shadow = o.visible_glossy = False
    return dict(scene=scene, objs=objs, meshes=meshes, seats=seats, lamps=lamps, lights=table, mats=mats, sun=sunlight(scene, light))


def eye_of(seats, number, row, seat):
    """Eye point and look direction for a seat, by its printed numbers."""
    si = next(i for i, s in enumerate(geo.SECTIONS) if s.number == number)
    m = (seats[:, 5] == si) & (seats[:, 6] == row)
    rows = seats[m]
    s = rows[np.argmin(np.abs(rows[:, 7] - seat))]
    p = np.array([s[0] - s[3] * 0.12, s[1] - s[4] * 0.12, s[2] + geo.EYE])
    return p, s


def camera(scene, eye, target, fov=75):
    from mathutils import Vector
    cam = bpy.data.cameras.new('cam')
    cam.sensor_fit = 'HORIZONTAL'
    cam.angle = math.radians(fov)
    cam.clip_start, cam.clip_end = 0.05, 2000
    ob = bpy.data.objects.new('cam', cam)
    scene.collection.objects.link(ob)
    ob.location = eye
    ob.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = ob
    return ob
