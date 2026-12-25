# The stadium

Everything behind `/showcase/santiago-bernabeu`: a model of the Santiago Bernabéu built from code, and
the light that Blender Cycles traces through it. The website only gets the packed result in
`public/showcase/bernabeu/`.

It is an independent model. It is not affiliated with or endorsed by Real Madrid C.F. and carries no
club crest or sponsor logo.

## Files

| File | What it does |
| --- | --- |
| `geo.py` | The whole stadium in plain numpy: bowl, seats, blocks and numbers, roof, screens, lights |
| `scene.py` | Turns it into a Blender scene with materials and lamps |
| `sky_air.py`, `sky/` | The skies: light scattered in clear air (Blender), then clouds marched through on the graphics card in a headless Edge |
| `looks.py` | The lights that are baked one by one: lamps, morning, noon, golden, dusk and overcast |
| `preview.py` | Path-traced stills from a few seats, to judge the model against photographs |
| `bake.py`, `extras.py`, `bake_all.sh` | Trace the light and store it per surface and per seat |
| `textures.py` | Close-up pictures of grass (real blades, seen from above), concrete, wear and turf. All tile, none is a photograph |
| `check_normals.py` | Checks that the surfaces face the right way |
| `export.py` | Packs model and light for the browser |

## Running it

Needs Blender 5.2 and a graphics card that Cycles can use (OptiX, about 15 minutes at 384 samples on
an RTX 4060), ffmpeg, and Edge for the clouds. `export.py` runs in Blender's own Python, which has numpy.

```bash
"$BLENDER" --background --python scripts/stadium/sky_air.py -- scripts/stadium/out/sky
node scripts/stadium/sky/clouds.mjs scripts/stadium/out/sky final
SPP=384 scripts/stadium/bake_all.sh
"$BLENDER_DIR/5.2/python/bin/python.exe" scripts/stadium/export.py scripts/stadium/out/bake public/showcase/bernabeu
```

`bake_all.sh noon dusk` bakes only the named lights. The close-up pictures are made apart, in under a minute:

```bash
"$BLENDER" --background --factory-startup --python scripts/stadium/textures.py -- public/showcase/bernabeu
```

## Time of day and weather

Light adds up, so each source is baked on its own and the viewer mixes them. `lib/stadium/moments.ts`
says how much of each a moment gets. The sun's direct light is left out of the bake: the viewer draws it
with a shadow map, which stays sharp, and only its bounced light is stored.

| File in `lib/stadium` | What it does |
| --- | --- |
| `moments.ts` | Table of times and weathers |
| `light.ts` | Mixes the baked lights into one |
| `sun.ts` | The sun's shadow picture |
| `show.ts` | What runs on the LED screens, with the live camera and the match clock |
| `air.ts` | Light shafts in the haze, and rain |
| `tracer.ts`, `trace.worker.ts` | Path tracing while the camera rests (Ultra, Extreme) |
| `liveTracer.ts` | Path tracing while the head turns (Extreme) |
| `keep.ts` | Puts the traced picture on screen, keeps it when the head turns and smooths what noise is left |

A seat does not move, so light found in one direction stays right when the head turns: `keep.ts` lays
it under the next view. Light from the LED screens is stored as an amount and coloured at the end, so
it follows the show.

`scripts/stadium/out/` is not in git. Any change in `geo.py` that moves or adds surfaces, seats or lamps
needs a new bake; `looks.py` and the skies too. `poster.webp` and `share.jpg` are pictures taken from the finished viewer: in
development the engine is on `window.stadium`, and `stadium.snapshot(480)` returns a traced picture.

## Where the figures come from

| Figure | Source |
| --- | --- |
| Pitch 105 × 68 m, capacity 78,297 | StadiumDB: https://stadiumdb.com/stadiums/esp/nuevo_santiago_bernabeu |
| Capacity 83,186 | Wikipedia: https://en.wikipedia.org/wiki/Santiago_Bernab%C3%A9u_Stadium |
| Roof opening, trusses, structure | schlaich bergermann partner: https://www.sbp.de/en/project/real-madrid-stadium-santiago-bernabeu/ and Trimble: https://www.trimble.com/en/blog/construction/article/santiago-bernabeu-stadium-renovation-project |
| Block numbers and levels | Seatseven: https://seatseven.io/laliga/santiago-bernabeu/ |
| 360° screen, 6.5 m on the sides and 11 m at the ends | Real Madrid: https://realmadrid.com/en-US/news/club/latest-news/el-santiago-bernabeu-estrena-su-espectacular-videomarcador-360-21-04-2024 |

Row counts, row depths, slopes and the exact place of stairs and tunnels are not published. They are
fitted to photographs, so the model has 72,294 seats and a view can differ a little from the real one.
