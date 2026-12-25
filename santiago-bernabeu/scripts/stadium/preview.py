"""Path-traced stills from a few seats, to judge the model against photographs.

blender --background --factory-startup --python scripts/stadium/preview.py -- OUT_DIR [view ...]
"""

import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo  # noqa: E402
import scene as S  # noqa: E402

VIEWS = {
    # name: (section, row, seat, target, field of view)
    'west-high': (501, 4, 6, (0, 8, 6), 88),
    'corner': (310, 5, 12, (-8, 6, 9), 88),
    'south-low': (122, 6, 9, (-20, 0, 4), 80),
    'north-high': (523, 6, 6, (0, 0, 8), 88),
    'east-top': (709, 5, 8, (0, -10, 4), 88),
}

args = sys.argv[sys.argv.index('--') + 1:]
out, wanted = args[0], args[1:] or list(VIEWS)
seats = geo.build_seats()
eyes = {}
for name in wanted:
    if name in VIEWS:
        sec, row, seat, target, fov = VIEWS[name]
        eyes[name] = (S.eye_of(seats, sec, row, seat)[0], target, fov)
if 'air' in wanted:
    eyes['air'] = ((150, -190, 150), (0, 0, 12), 50)

t = time.time()
b = S.build(eyes=[e[0] for n, e in eyes.items() if n != 'air'])
scene = b['scene']
print('built', round(time.time() - t, 1), 's')
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
scene.cycles.samples = int(os.environ.get('SPP', 96))
scene.cycles.use_denoising = True
scene.cycles.denoiser = 'OPTIX'
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 4
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Medium High Contrast'
scene.view_settings.exposure = float(os.environ.get('EV', 0))
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 90
for name, (eye, target, fov) in eyes.items():
    t = time.time()
    S.camera(scene, eye, target, fov)
    scene.render.filepath = os.path.join(out, f'{name}.jpg')
    bpy.ops.render.render(write_still=True)
    print('rendered', name, round(time.time() - t, 1), 's')
