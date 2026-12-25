// Ray tracing for the Ultra and Extreme settings. While the camera rests, every pixel follows real
// light paths: one ray to the scene, a shadow ray to a lamp or the sun, and one bounce (two on
// Extreme) that ends in the light baked in Blender. Samples pile up in a floating point picture that
// fades in over the normal rendering. liveTracer.ts uses the same shader while the head turns.
import * as THREE from 'three'
import type { GpuTimer } from './gpuTimer'
import type { StadiumModel } from './model'
import type { MixedLight } from './light'
import { COMMON, KIND, SCREEN_TILE, SUN, SURFACES } from './shaders'
import type { Pack, TraceInit, TraceLight, TraceMesh, TraceNear, TraceReply } from './trace.worker'

type Uniforms = Record<string, THREE.IUniform>

const WIDTH = 4096
const NEAR_TRIS = 320_000
const NEAR_VERTS = 480_000

// Cells that remember which small lamps reach them
const GRID = { min: [-114, -2, -102], cell: 6, size: [38, 10, 34] }

export const TRACE_VERTEX = /* glsl */ `
  void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }
`

export const TRACE_FRAGMENT = /* glsl */ `
  ${COMMON}
  ${SUN}
  uniform highp sampler2D uNodes, uTris, uLights;
  uniform highp usampler2D uVerts;
  uniform sampler2D uLightMap, uPitchMap;
  uniform vec4 uMatA[32], uMatB[32]; // colour and roughness; kind, metalness, where the light is
  uniform mat4 uUnproject;
  uniform vec3 uEye;
  uniform vec2 uSize;
  uniform float uSample, uPixelAngle, uLamps;
  uniform int uRoot, uNearRoot, uSteps, uDepth, uBig, uSmall, uCandidates;
  uniform highp usampler2D uGrid;
  uniform highp sampler2D uSpots, tMean; // places on the LED screens; the colours they show on average
  uniform vec2 uSpotArea; // square metres a place stands for: on the ring, on the ribbon and boards

  #ifdef LIVE
    // What the paths bring, the distance; what the plain picture shows there; which way it faces
    layout(location = 0) out highp vec4 oTraced;
    layout(location = 1) out highp vec4 oPlain;
    layout(location = 2) out highp vec4 oFacing;
  #else
    // Light, and how much of it is still to be coloured by the LED screens (see keep.ts)
    layout(location = 0) out highp vec4 oLight;
    layout(location = 1) out highp vec4 oLed;
  #endif

  #define SPOT 1.0 // the brightness the choice between lamps and screens assumes

  ivec2 at(int i) { return ivec2(i & ${WIDTH - 1}, i >> 12); }

  uint state;
  float rnd() {
    state = state * 747796405u + 2891336453u;
    uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float((w >> 22u) ^ w) / 4294967296.0;
  }
  // Sample sequences that fill the range evenly, shifted differently for every pixel
  vec2 shift2(float k) {
    vec2 p = gl_FragCoord.xy + k * 37.17;
    return vec2(hash12(p), hash12(p.yx + 91.7));
  }
  vec2 even2(float k, vec2 step) { return fract(shift2(k) + uSample * step); }

  struct Hit { float t; int tri; vec2 b; };

  // Entry distance into a box, or a huge number when the ray misses it
  float enter(vec3 lo, vec3 hi, vec3 ro, vec3 inv, float limit) {
    vec3 a = (lo - ro) * inv, b = (hi - ro) * inv;
    vec3 n = min(a, b), f = max(a, b);
    float t0 = max(max(n.x, n.y), max(n.z, 0.0)), t1 = min(min(f.x, f.y), min(f.z, limit));
    return t0 <= t1 ? t0 : 1e30;
  }

  bool walk(vec3 ro, vec3 rd, inout Hit hit, bool any) {
    vec3 inv = 1.0 / (rd + vec3(equal(rd, vec3(0.0))) * 1e-9);
    int stack[40];
    int sp = 0;
    int cur = uRoot;
    if (uNearRoot != 0x7fffffff) stack[sp++] = uNearRoot;
    bool found = false;
    for (int step = 0; step < uSteps; step++) {
      bool pop = true;
      if (cur >= 0) {
        int o = cur * 4;
        vec4 a = texelFetch(uNodes, at(o), 0), b = texelFetch(uNodes, at(o + 1), 0);
        vec4 c = texelFetch(uNodes, at(o + 2), 0), d = texelFetch(uNodes, at(o + 3), 0);
        float l = enter(a.xyz, b.xyz, ro, inv, hit.t), r = enter(c.xyz, d.xyz, ro, inv, hit.t);
        int li = int(a.w), ri = int(b.w);
        if (l < 1e29 && r < 1e29) {
          bool first = l <= r;
          cur = first ? li : ri;
          if (sp < 40) stack[sp++] = first ? ri : li;
          pop = false;
        } else if (l < 1e29) { cur = li; pop = false; }
        else if (r < 1e29) { cur = ri; pop = false; }
      } else {
        int code = -cur - 1;
        int first = code >> 3, count = code & 7;
        for (int k = 0; k < count; k++) {
          int o = (first + k) * 3;
          vec3 v0 = texelFetch(uTris, at(o), 0).xyz;
          vec3 e1 = texelFetch(uTris, at(o + 1), 0).xyz - v0, e2 = texelFetch(uTris, at(o + 2), 0).xyz - v0;
          vec3 p = cross(rd, e2);
          float det = dot(e1, p);
          float q = 1.0 / det;
          vec3 s = ro - v0;
          float u = dot(s, p) * q;
          vec3 w = cross(s, e1);
          float v = dot(rd, w) * q, t = dot(e2, w) * q;
          if (abs(det) > 1e-12 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0 && t < hit.t) {
            hit = Hit(t, first + k, vec2(u, v));
            found = true;
          }
        }
        if (any && found) return true;
      }
      if (pop) {
        if (sp == 0) break;
        cur = stack[--sp];
      }
    }
    return found;
  }

  vec3 unpackNormal(uint x) {
    ivec3 n = ivec3(int(x << 24) >> 24, int(x << 16) >> 24, int(x << 8) >> 24);
    return vec3(n) / 127.0;
  }
  vec3 unpackBytes(uint y) { return vec3(float(y & 255u), float((y >> 8) & 255u), float((y >> 16) & 255u)) / 255.0; }
  // Where on a seat, in metres (see addSeat in trace.worker.ts)
  vec3 unpackLocal(uint y) { return vec3(float(y & 2047u) / 2047.0 - 0.5, float((y >> 11) & 2047u) / 2047.0, float(y >> 22) / 1023.0 - 0.5); }
  vec2 unpackPair(uint y) { return vec2(float(y & 65535u), float(y >> 16)) / 65535.0; }

  struct Place {
    vec3 p, n, g; // position, shading normal, true normal
    vec3 albedo, light, emit;
    float rough, metal, gloss;
    int kind, side; // which part of the LED screens it is
  };

  Place placeAt(Hit h, vec3 ro, vec3 rd, float away, bool first) {
    int o = h.tri * 3;
    vec4 t0 = texelFetch(uTris, at(o), 0), t1 = texelFetch(uTris, at(o + 1), 0), t2 = texelFetch(uTris, at(o + 2), 0);
    uvec4 a = texelFetch(uVerts, at(int(t0.w)), 0), b = texelFetch(uVerts, at(int(t1.w)), 0), c = texelFetch(uVerts, at(int(t2.w)), 0);
    vec3 w = vec3(1.0 - h.b.x - h.b.y, h.b);
    int id = int(a.x >> 24);
    vec4 ma = uMatA[id], mb = uMatB[id];
    Place s;
    s.kind = int(mb.x);
    s.p = t0.xyz * w.x + t1.xyz * w.y + t2.xyz * w.z;
    s.g = normalize(cross(t1.xyz - t0.xyz, t2.xyz - t0.xyz));
    bool back = dot(s.g, rd) > 0.0;
    if (back) s.g = -s.g;
    s.n = normalize(unpackNormal(a.x) * w.x + unpackNormal(b.x) * w.y + unpackNormal(c.x) * w.z + s.g * 1e-4);
    if (dot(s.n, s.g) < 0.0) s.n = -s.n;
    vec2 uv = uintBitsToFloat(a.zw) * w.x + uintBitsToFloat(b.zw) * w.y + uintBitsToFloat(c.zw) * w.z;
    s.albedo = ma.rgb;
    s.rough = ma.w;
    s.metal = mb.y;
    s.gloss = 1.0;
    s.emit = vec3(0.0);
    s.side = -1;
    vec2 luv = vec2(0.0);
    if (mb.z < 0.5) s.light = decodeLight(unpackBytes(a.y) * w.x + unpackBytes(b.y) * w.y + unpackBytes(c.y) * w.z);
    else {
      luv = unpackPair(a.y) * w.x + unpackPair(b.y) * w.y + unpackPair(c.y) * w.z;
      s.light = decodeLight(mb.z < 1.5 ? textureLod(uLightMap, luv, 0.0).rgb : textureLod(uPitchMap, luv, 0.0).rgb);
    }
    if (s.kind == ${KIND.screen} || s.kind == ${KIND.ribbon} || s.kind == ${KIND.boards}) {
      s.emit = back ? vec3(0.006) : ledColour(s.kind, uv);
      s.side = back ? -1 : s.kind != ${KIND.screen} ? 2 : fract(uv.x / ${SCREEN_TILE.toFixed(3)} + 0.5) < 0.5 ? 0 : 1;
      s.albedo = vec3(0.0);
    } else if (s.kind == ${KIND.lamp} || s.kind == ${KIND.glow}) {
      s.emit = ma.rgb;
      s.albedo = vec3(0.0);
    } else if (s.kind == ${KIND.grass}) {
      s.albedo = grassColour(s.p.xz, -rd, vec2(max(away * uPixelAngle * 0.7, first ? 0.0 : 0.3)));
      s.gloss = GRASS_GLOSS;
    } else if (s.kind == ${KIND.track}) {
      s.albedo = trackColour(s.p.xz, ma.rgb, vec2(0.0));
    } else if (s.kind == ${KIND.concrete}) {
      if (first) {
        float along = mb.z < 0.5 ? dot(s.p.xz, vec2(s.n.z, -s.n.x)) : luv.x * 480.0;
        vec2 q = abs(s.n.y) > 0.5 ? s.p.xz : vec2(along, s.p.y);
        vec2 bump;
        concreteSkin(q, abs(s.n.y) > 0.5, vec2(away * uPixelAngle * 0.7), s.albedo, s.rough, bump);
        // Tilt the surface by its grain
        vec3 tx = abs(s.n.y) > 0.5 ? vec3(1, 0, 0) : normalize(vec3(s.n.z, 0, -s.n.x));
        vec3 ty = cross(s.n, tx);
        s.n = normalize(s.n + (tx * bump.x + ty * bump.y) * 0.7);
      }
    } else if (s.kind == ${KIND.paving}) {
      s.albedo *= 0.96 * exp(-max(0.0, length(s.p.xz) - 130.0) * 0.012);
    } else if (s.kind == ${KIND.seat}) {
      s.albedo = seatTint(s.albedo, uv.x);
      if (first && away < 16.0) {
        vec3 local = unpackLocal(a.w) * w.x + unpackLocal(b.w) * w.y + unpackLocal(c.w) * w.z;
        bool flat_ = abs(s.n.y) > 0.6;
        vec2 bump;
        seatSkin(flat_ ? local.xz : local.xy, uv.x, s.n.y, away, vec2(away * uPixelAngle * 0.7), s.albedo, s.rough, bump);
        vec3 tx = normalize(flat_ ? vec3(1, 0, 0) : vec3(s.n.z, 0, -s.n.x));
        s.n = normalize(s.n + (tx * bump.x + cross(s.n, tx) * bump.y) * 0.35);
      }
    }
    if (uWet > 0.0 && s.n.y > 0.5 && s.kind >= ${KIND.concrete} && s.kind <= ${KIND.track}) {
      float wet = wetness(s.p);
      float pool = smoothstep(0.45, 0.75, valueNoise(s.p.xz * 0.55) * 0.7 + valueNoise(s.p.xz * 2.1) * 0.3);
      if (s.kind == ${KIND.grass}) {
        s.albedo *= 1.0 - 0.32 * wet;
        s.gloss = mix(s.gloss, 0.55, wet);
        s.rough = mix(s.rough, 0.42, wet);
      } else {
        s.albedo *= 1.0 - 0.5 * wet;
        s.rough = mix(s.rough, mix(0.34, 0.06, pool), wet);
        if (first) s.n = normalize(mix(s.n, s.g, 0.85 * wet * pool));
      }
    }
    return s;
  }

  mat3 basis(vec3 n) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z), b = n.x * n.y * a;
    return mat3(vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3(b, s + n.y * n.y * a, -n.y), n);
  }

  float ggx(float nh, float a) { float d = nh * nh * (a * a - 1.0) + 1.0; return a * a / (PI * d * d); }
  float shade1(float c, float a) { return 2.0 * c / (c + sqrt(a * a + (1.0 - a * a) * c * c)); }

  // Light that lamp i would send to a point, before shadows. Diffuse in units of the baked light.
  float lampReach(int i, vec3 p, vec3 n, out vec3 to, out float dist, out vec3 tint) {
    vec4 a = texelFetch(uLights, ivec2(0, i), 0), b = texelFetch(uLights, ivec2(1, i), 0), c = texelFetch(uLights, ivec2(2, i), 0);
    to = a.xyz - p;
    dist = length(to);
    to /= dist;
    tint = c.rgb;
    float k = clamp((dot(-to, b.xyz) - b.w) / (1.0 - b.w), 0.0, 1.0);
    k = k * k * (3.0 - 2.0 * k);
    return a.w * uLamps * k * max(dot(n, to), 0.0) / max(dist * dist, 0.05);
  }

  float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
  vec3 part(int side) { return vec3(side == 0, side == 1, side == 2); }

  void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    state = uint(px.x) * 1973u + uint(px.y) * 9277u + uint(uSample) * 26699u + 1u;
    rnd();
    vec2 jitter = even2(1.0, vec2(0.7548776662, 0.5698402910));
    vec2 ndc = (vec2(px) + jitter) / uSize * 2.0 - 1.0;
    vec4 far = uUnproject * vec4(ndc, 1.0, 1.0);
    vec3 ro = uEye, rd = normalize(far.xyz / far.w - uEye);

    vec3 sum = vec3(0.0), pending = vec3(0.0), through = vec3(1.0), after = vec3(0.0), nextRo = vec3(0.0), nextRd = vec3(0.0);
    vec3 plain = vec3(0.0), facing = vec3(0.0), led = vec3(0.0), pendingLed = vec3(0.0);
    bool mirrored = false; // whether the last bounce was a reflection
    float cover = 1.0, away = -1.0;
    bool shadow = false;
    int corner = 0; // surfaces met so far
    float sharpness = 0.0;
    Hit h = Hit(3000.0, -1, vec2(0.0));
    for (int leg = 0; leg <= uDepth * 2; leg++) {
      bool got = walk(ro, rd, h, shadow);
      if (shadow) {
        if (!got) { sum += pending; led += pendingLed; }
        if (dot(after, vec3(1.0)) <= 0.0) break;
        through = after;
        ro = nextRo;
        rd = nextRd;
        h = Hit(3000.0, -1, vec2(0.0));
        shadow = false;
        continue;
      }
      if (!got) {
        sum += through * skyColour(rd, corner == 0 ? 0.0 : 2.0);
        if (corner == 0) cover = 0.0; // the plain picture has the sky with its sun
        break;
      }
      Place s = placeAt(h, ro, rd, h.t, corner == 0);
      bool glows = dot(s.emit, vec3(1.0)) > 0.0;
      if (corner > 0) {
        // Lamps are skipped because the shadow ray has counted them. The small warm strips are
        // capped: a rare direct hit would leave a speck.
        if (s.kind == ${KIND.lamp}) break;
        if (glows) {
          if (s.side < 0) sum += through * min(s.emit, vec3(2.5));
          else if (mirrored) {
            // A clear reflection shows the picture itself, a blurred one only its colour
            if (sharpness > 0.5) sum += through * min(s.emit, vec3(4.0));
            else {
              #ifdef LIVE
                sum += through * texelFetch(tMean, ivec2(s.side, 0), 0).rgb;
              #else
                led += min(lum(through), 2.0) * part(s.side);
              #endif
            }
          } // otherwise the ray towards the screens has counted it
          break;
        }
        if (corner == uDepth) {
          // The end of the path: take the baked light, which already holds every further bounce
          vec3 light = s.light;
          if (sunUp()) {
            float nl = dot(s.g, uSunDir) > 0.0 ? max(dot(s.n, uSunDir), 0.0) : 0.0;
            if (nl > 0.0) light += uSunLight * nl * sunHard(s.p + s.g * 0.06 + uSunDir * 0.05);
          }
          sum += through * s.albedo * light * (s.metal > 0.5 ? 0.8 : 1.0);
          break;
        }
      } else {
        away = h.t;
        facing = s.g;
        if (glows) { cover = 0.0; break; } // lamps and live screens show through from the plain picture
      }

      vec3 v = -rd;
      float nv = max(dot(s.n, v), 0.02);
      // After a bounce, small highlights are left out: they come back as specks
      float alpha = max(s.rough * s.rough, corner == 0 ? 0.02 : 0.2);
      vec3 f0 = mix(vec3(0.04), s.albedo, s.metal) * s.gloss;
      float dull = s.gloss < 0.9 ? s.gloss : 1.0; // grass hides its own reflections
      vec3 f = fresnel(nv, f0, s.rough) * dull;
      vec3 base = s.albedo * (1.0 - s.metal) * (1.0 - f);
      vec3 origin = s.p + s.g * (0.0015 + h.t * 2e-5);
      #ifdef LIVE
        if (corner == 0) {
          bool outside = s.kind == ${KIND.slat} || s.kind == ${KIND.paving};
          float seen = sunUp() && dot(s.n, uSunDir) > 0.0 ? sunSoft(s.p, s.n, rnd()) : 0.0;
          plain = shadeSurface(s.n, v, s.albedo, s.rough, s.metal, s.light, seen, s.gloss, outside, s.kind == ${KIND.seat} || s.kind == ${KIND.grass} ? 0.0 : s.p.y);
        }
      #endif

      // Pick one lamp, in proportion to what each would add before shadows. The big ones reach
      // everywhere, so an even spread of them stands for all. Of the small ones under the tiers, the
      // eight that matter here come from a grid and are all weighed; one random other covers the rest.
      float total = 0.0;
      int lamp = -1;
      vec3 to, tint;
      float dist;
      float start = shift2(5.0).x + uSample * 0.6180339887;
      for (int k = 0; k < uCandidates; k++) {
        int i = min(int(fract(start + (float(k) + rnd()) / float(uCandidates)) * float(uBig)), uBig - 1);
        float reach = lampReach(i, s.p, s.n, to, dist, tint) * float(uBig) / float(uCandidates);
        total += reach;
        if (rnd() * total < reach) lamp = i;
      }
      ivec3 cell = clamp(ivec3((s.p - vec3(${GRID.min.map(v => v.toFixed(1)).join(', ')})) / ${GRID.cell.toFixed(1)}), ivec3(0), ivec3(${GRID.size.map(v => v - 1).join(', ')}));
      ivec2 slot = ivec2(cell.x * 2, cell.y * ${GRID.size[2]} + cell.z);
      uvec4 g0 = texelFetch(uGrid, slot, 0), g1 = texelFetch(uGrid, slot + ivec2(1, 0), 0);
      uint other = uint(min(int(rnd() * float(uSmall)), uSmall - 1));
      for (int k = 0; k < 9; k++) {
        uint n = k < 4 ? g0[k] : k < 8 ? g1[k - 4] : other;
        if (k == 8 && (any(equal(g0, uvec4(other))) || any(equal(g1, uvec4(other))))) break;
        int i = uBig + int(n);
        float reach = lampReach(i, s.p, s.n, to, dist, tint) * (k == 8 ? float(uSmall) : 1.0);
        total += reach;
        if (rnd() * total < reach) lamp = i;
      }
      // So are the LED screens: two places on the ring, two on the ribbon and boards. They are weighed as
      // if all shone alike; what they show is multiplied in later.
      int spot = -1;
      vec3 spotAt = vec3(0.0);
      for (int k = 0; k < 4; k++) {
        int which = k >> 1, i = min(int(rnd() * 2048.0), 2047);
        vec4 a = texelFetch(uSpots, ivec2(i, which * 2), 0);
        vec3 face = texelFetch(uSpots, ivec2(i, which * 2 + 1), 0).xyz, l = a.xyz - s.p;
        float d2 = dot(l, l);
        l /= sqrt(d2);
        float reach = max(dot(s.n, l), 0.0) * max(-dot(face, l), 0.0) * uSpotArea[which] * 0.5 / (PI * max(d2, 0.4)) * SPOT;
        total += reach;
        if (rnd() * total < reach) { spot = int(a.w); spotAt = a.xyz; }
      }
      // The sun is one more lamp. Its depth picture tells where asking for it is pointless; the ray
      // still decides, so the guess only steers the choice.
      bool sun = false;
      if (sunUp()) {
        float nl = dot(s.g, uSunDir) > 0.0 ? max(dot(s.n, uSunDir), 0.0) : 0.0;
        if (nl > 0.0) {
          vec3 q = sunPlace(origin + s.g * 0.05);
          float lit = 0.0, wide = 0.35 * uShadowSize.y;
          for (int k = 0; k < 4; k++) lit += step(q.z, textureLod(uShadow, q.xy + (vec2(k & 1, k >> 1) - 0.5) * wide, 0.0).r + 2e-4);
          float reach = dot(uSunLight, vec3(0.3333)) * nl * (lit > 0.0 ? 1.0 : 0.05);
          total += reach;
          if (rnd() * total < reach) {
            sun = true;
            // Undo the guess: what arrives does not depend on it
            total *= lit > 0.0 ? 1.0 : 20.0;
          }
        }
      }
      h = Hit(0.0, -1, vec2(0.0));
      pending = pendingLed = vec3(0.0);
      if (spot >= 0 && !sun) {
        to = spotAt - origin;
        dist = length(to);
        to /= dist;
        if (dot(s.n, to) > 0.0 && dot(s.g, to) > 0.0) {
          vec3 k = through * base * total / SPOT;
          #ifdef LIVE
            pending = k * texelFetch(tMean, ivec2(spot, 0), 0).rgb;
          #else
            pendingLed = min(lum(k), 4.0) * part(spot);
          #endif
          ro = origin;
          rd = to;
          h.t = dist * 0.998 - 0.03;
        }
      } else if (sun || lamp >= 0) {
        vec2 u = corner == 0 ? even2(3.0, vec2(0.8191725134, 0.6710436067)) : vec2(rnd(), rnd());
        float radius = 0.0;
        if (sun) {
          // A point on its disc, half a degree wide
          to = normalize(uSunDir + basis(uSunDir) * vec3(sqrt(u.x) * 0.00465 * vec2(cos(u.y * 6.2831853), sin(u.y * 6.2831853)), 0.0));
          tint = uSunLight / max(dot(uSunLight, vec3(0.3333)), 1e-6);
          dist = 900.0;
        } else {
          vec4 a = texelFetch(uLights, ivec2(0, lamp), 0);
          radius = texelFetch(uLights, ivec2(2, lamp), 0).w;
          float z = u.x * 2.0 - 1.0, w = sqrt(1.0 - z * z) * radius;
          vec3 q = a.xyz + vec3(w * cos(u.y * 6.2831853), z * radius, w * sin(u.y * 6.2831853));
          to = q - origin;
          tint = texelFetch(uLights, ivec2(2, lamp), 0).rgb;
          dist = length(to);
          to /= dist;
        }
        float nl = max(dot(s.n, to), 0.0);
        if (nl > 0.0 && dot(s.g, to) > 0.0) {
          vec3 hv = normalize(to + v);
          float nh = max(dot(s.n, hv), 0.0);
          vec3 fh = (f0 + (1.0 - f0) * pow(1.0 - max(dot(v, hv), 0.0), 5.0)) * dull;
          vec3 shine = fh * ggx(nh, alpha) * shade1(nl, alpha) * shade1(nv, alpha) / (4.0 * nl * nv) * PI;
          pending = through * (base + min(shine, vec3(corner == 0 ? 4.0 : 0.5))) * tint * total;
          ro = origin;
          rd = to;
          h.t = max(dist - radius - 0.35, 0.01);
        }
      }

      // The bounce: a mirror-like ray or a diffuse one
      float fl = dot(f, vec3(0.3333)), bl = dot(base, vec3(0.3333));
      float chance = clamp(fl / max(fl + bl, 1e-4), 0.12, 0.88);
      if (s.metal > 0.5) chance = 1.0;
      vec2 u = corner == 0 ? even2(2.0, vec2(0.7548776662, 0.5698402910)) : vec2(rnd(), rnd());
      mat3 m = basis(s.n);
      nextRo = origin;
      mirrored = rnd() < chance;
      if (corner == 0) sharpness = step(alpha, 0.075);
      if (mirrored) {
        float phi = u.x * 6.2831853, c2 = (1.0 - u.y) / (1.0 + (alpha * alpha - 1.0) * u.y);
        float st = sqrt(max(0.0, 1.0 - c2));
        vec3 hv = m * vec3(st * cos(phi), st * sin(phi), sqrt(c2));
        nextRd = reflect(-v, hv);
        float nl = dot(s.n, nextRd), nh = max(dot(s.n, hv), 1e-3), vh = max(dot(v, hv), 1e-3);
        vec3 fh = (f0 + (1.0 - f0) * pow(1.0 - vh, 5.0)) * dull;
        after = nl > 0.0 && dot(s.g, nextRd) > 0.0 ? min(fh * shade1(nl, alpha) * shade1(nv, alpha) * vh / (nh * nv) / chance, vec3(4.0)) : vec3(0.0);
      } else {
        float r = sqrt(u.x), phi = u.y * 6.2831853;
        nextRd = m * vec3(r * cos(phi), r * sin(phi), sqrt(1.0 - u.x));
        after = dot(s.g, nextRd) > 0.0 ? base / (1.0 - chance) : vec3(0.0);
      }
      after *= through;
      shadow = true;
      corner++;
    }
    if (any(isnan(sum)) || any(isinf(sum))) sum = vec3(0.0);
    #ifdef LIVE
      if (any(isnan(plain)) || any(isinf(plain))) plain = vec3(0.0);
      if (cover < 0.5) sum = plain = vec3(0.0);
      oTraced = vec4(min(sum, plain * 6.0 + 0.6), away);
      oPlain = vec4(min(plain, vec3(60.0)), cover);
      oFacing = vec4(facing, 0.0);
    #else
      if (any(isnan(led)) || any(isinf(led))) led = vec3(0.0);
      oLight = vec4(min(sum, vec3(40.0)) * cover, cover);
      // The last number tells how much the samples of a pixel differ
      float bright = min(lum(sum) + lum(led), 40.0) * cover;
      oLed = vec4(led * cover, bright * bright);
    #endif
  }
`

function dataTexture(data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>, rows: number) {
  const whole = data instanceof Uint32Array
  const t = new THREE.DataTexture(data, WIDTH, rows, whole ? THREE.RGBAIntegerFormat : THREE.RGBAFormat, whole ? THREE.UnsignedIntType : THREE.FloatType)
  if (whole) t.internalFormat = 'RGBA32UI'
  t.needsUpdate = true
  return t
}

// Places spread evenly over the LED screens, each with the way it faces and the part it belongs to
function spotsOn(model: StadiumModel) {
  const N = 2048
  const data = new Float32Array(N * 4 * 4)
  const area = new THREE.Vector2()
  let seed = 7
  const random = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646
  const sets = [model.meshes.filter(m => m.name === 'screen'), model.meshes.filter(m => m.material === 'led' && m.name !== 'screen')]
  sets.forEach((meshes, set) => {
    const list: { m: (typeof meshes)[number]; t: number; sum: number }[] = []
    let sum = 0
    const [a, b, c] = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()]
    const corners = (m: (typeof meshes)[number], t: number) => {
      a.fromArray(m.position, m.index[t] * 3)
      b.fromArray(m.position, m.index[t + 1] * 3).sub(a)
      c.fromArray(m.position, m.index[t + 2] * 3).sub(a)
    }
    const face = new THREE.Vector3()
    for (const m of meshes)
      for (let t = 0; t < m.index.length; t += 3) {
        corners(m, t)
        sum += face.crossVectors(b, c).length() / 2
        list.push({ m, t, sum })
      }
    area.setComponent(set, sum)
    let k = 0
    for (let i = 0; i < N; i++) {
      while (k < list.length - 1 && list[k].sum < ((i + 0.5) / N) * sum) k++
      const { m, t } = list[k]
      corners(m, t)
      let [u, v] = [random(), random()]
      if (u + v > 1) [u, v] = [1 - u, 1 - v]
      face.crossVectors(b, c).normalize()
      const across = m.uv ? m.uv[m.index[t] * 2] * (1 - u - v) + m.uv[m.index[t + 1] * 2] * u + m.uv[m.index[t + 2] * 2] * v : 0
      const tile = (((across / SCREEN_TILE + 0.5) % 1) + 1) % 1
      data.set([a.x + b.x * u + c.x * v, a.y + b.y * u + c.y * v, a.z + b.z * u + c.z * v, set ? 2 : tile < 0.5 ? 0 : 1], (set * 2 * N + i) * 4)
      data.set([face.x, face.y, face.z, 0], ((set * 2 + 1) * N + i) * 4)
    }
  })
  const spots = new THREE.DataTexture(data, N, 4, THREE.RGBAFormat, THREE.FloatType)
  spots.needsUpdate = true
  return { uSpots: { value: spots }, uSpotArea: { value: area } }
}

export class Tracer {
  samples = 0
  readonly target: THREE.WebGLRenderTarget
  readonly uniforms: Uniforms
  private worker: Worker
  private material: THREE.ShaderMaterial
  private scene = new THREE.Scene()
  private camera = new THREE.Camera()
  private quad: THREE.Mesh
  private packs: { nodes: Float32Array<ArrayBuffer>; tris: Float32Array<ArrayBuffer>; verts: Uint32Array<ArrayBuffer>; base: { node: number; tri: number; vert: number } } | null = null
  private collapsed: { slots: Uint32Array; backup: Float32Array } | null = null
  private ticket = 0
  private litTicket = 0
  private lit: { id: number; name: string }[] = [] // the meshes in the order the worker knows them
  private lamps: { at: THREE.Vector4; full: THREE.Vector4 }[] = []
  private nearReady = true
  private lightReady = true
  private compiled = false
  private row = 0
  private strip = 0.04 // share of the picture traced per frame
  private disposed = false

  static supported(renderer: THREE.WebGLRenderer) {
    return Boolean(renderer.extensions.get('EXT_color_buffer_float') && renderer.extensions.get('EXT_float_blend')) && renderer.capabilities.maxTextureSize >= WIDTH
  }

  constructor(
    private renderer: THREE.WebGLRenderer,
    model: StadiumModel,
    light: MixedLight,
    shared: Uniforms,
    lampScale: number,
    defines: Record<string, number | string>,
    readonly settings: { depth: number; samples: number; budget: number }, // budget: milliseconds of the graphics card's time per frame
    private timer: GpuTimer,
    private onError: () => void,
  ) {
    const a: THREE.Vector4[] = []
    const b: THREE.Vector4[] = []
    const meshes: TraceMesh[] = []
    const led: Record<string, number> = { screen: KIND.screen, ribbon: KIND.ribbon, boards: KIND.boards }
    for (const m of model.meshes) {
      if (m.material === 'glass' || m.material === 'net') continue
      const id = a.length
      const lit = m.lightUv ? (m.name === 'pitch' ? 2 : 1) : 0
      const emit = model.emit[m.material]
      if (emit) {
        const k = m.material === 'lamp' ? lampScale : 1
        a.push(new THREE.Vector4(emit[0] * k, emit[1] * k, emit[2] * k, 1))
        if (!led[m.name]) this.lamps.push({ at: a[id], full: a[id].clone() })
        b.push(new THREE.Vector4(led[m.name] ?? (m.material === 'lamp' ? KIND.lamp : KIND.glow), 0, 0, 0))
      } else {
        const s = SURFACES[m.material]
        const c = model.albedo[m.name === 'steps' ? 'step' : m.material]
        a.push(new THREE.Vector4(c[0], c[1], c[2], s.rough))
        b.push(new THREE.Vector4(s.kind, s.metal, lit, 0))
      }
      meshes.push({ id, position: m.position, normal: m.normal, index: m.index, lightUv: m.lightUv, light: light.verts[m.name], uv: m.uv })
      this.lit.push({ id, name: m.name })
    }
    const seatId = a.length
    const seat = model.albedo.seat
    a.push(new THREE.Vector4(seat[0], seat[1], seat[2], SURFACES.seat.rough), new THREE.Vector4(0.1, 0.105, 0.11, 0.35), new THREE.Vector4(0.72, 0.72, 0.72, 0.4))
    b.push(new THREE.Vector4(KIND.seat, 0, 0, 0), new THREE.Vector4(KIND.plain, 0, 0, 0), new THREE.Vector4(KIND.plain, 0, 0, 0))
    while (a.length < 32) {
      a.push(new THREE.Vector4())
      b.push(new THREE.Vector4())
    }

    const n = model.lights.length
    const lights = new Float32Array(n * 12)
    model.lights.forEach((l, i) => {
      // Blender's axes to three.js's; watts to the units of the baked light
      lights.set([l[0], l[2], -l[1], l[6] / (4 * Math.PI) / Math.PI, l[3], l[5], -l[4], Math.cos(l[7] / 2), l[9], l[10], l[11], l[8]], i * 12)
    })
    // The big lamps come first in the list, then the many small ones under the tiers
    const big = model.lights.findIndex(l => l[6] < 700)
    const small = n - big
    const [gx, gy, gz] = GRID.size
    const grid = new Uint16Array(gx * 2 * gy * gz * 4)
    const score = new Float32Array(small)
    for (let y = 0; y < gy; y++)
      for (let z = 0; z < gz; z++)
        for (let x = 0; x < gx; x++) {
          const at = [x, y, z].map((v, k) => GRID.min[k] + (v + 0.5) * GRID.cell)
          for (let i = 0; i < small; i++) {
            const o = (big + i) * 12
            const d = [lights[o] - at[0], lights[o + 1] - at[1], lights[o + 2] - at[2]]
            const far = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
            // Lamps shine down: one that hangs below the whole cell is no use to it
            score[i] = d[1] < -GRID.cell / 2 ? -far : 1e4 / (far + 4)
          }
          const best = Array.from({ length: 8 }, () => {
            let k = 0
            for (let i = 1; i < small; i++) if (score[i] > score[k]) k = i
            score[k] = -Infinity
            return k
          })
          grid.set(best, ((y * gz + z) * gx * 2 + x * 2) * 4)
        }
    const gridTexture = new THREE.DataTexture(grid, gx * 2, gy * gz, THREE.RGBAIntegerFormat, THREE.UnsignedShortType)
    gridTexture.internalFormat = 'RGBA16UI'
    gridTexture.needsUpdate = true

    const lightTexture = new THREE.DataTexture(lights, 3, n, THREE.RGBAFormat, THREE.FloatType)
    lightTexture.needsUpdate = true

    this.uniforms = {
      ...shared,
      uNodes: { value: null },
      uTris: { value: null },
      uVerts: { value: null },
      uLights: { value: lightTexture },
      uMatA: { value: a },
      uMatB: { value: b },
      uUnproject: { value: new THREE.Matrix4() },
      uEye: { value: new THREE.Vector3() },
      uSize: { value: new THREE.Vector2(1, 1) },
      uSample: { value: 0 },
      uPixelAngle: { value: 0.001 },
      uRoot: { value: 0 },
      uNearRoot: { value: 0x7fffffff },
      uSteps: { value: 420 },
      uDepth: { value: settings.depth },
      uGrid: { value: gridTexture },
      uBig: { value: big },
      uSmall: { value: small },
      uCandidates: { value: 10 },
      ...spotsOn(model),
    }
    this.material = new THREE.ShaderMaterial({
      vertexShader: TRACE_VERTEX,
      fragmentShader: TRACE_FRAGMENT,
      glslVersion: THREE.GLSL3,
      uniforms: this.uniforms,
      defines,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneFactor,
    })
    this.target = new THREE.WebGLRenderTarget(1, 1, { count: 2, type: THREE.FloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false })
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)), this.material)
    this.quad.frustumCulled = false
    this.scene.add(this.quad)

    this.worker = new Worker(new URL('./trace.worker.ts', import.meta.url), { type: 'module' })
    this.worker.onmessage = (e: MessageEvent<TraceReply>) => this.receive(e.data)
    this.worker.onerror = () => this.onError()
    const init: TraceInit = { type: 'init', meshes, seats: { ...model.seats, light: light.seats, tint: light.tint }, seatMeshes: model.seatMeshes, seatId, gamma: model.gamma }
    this.worker.postMessage(init)
  }

  private receive(msg: TraceReply) {
    if (this.disposed) return
    const u = this.material.uniforms
    if (msg.type === 'world') {
      const p = msg.pack
      const rows = (texels: number) => Math.ceil(texels / WIDTH)
      const counts = { node: p.nodes.length / 16, tri: p.tris.length / 12, vert: p.verts.length / 4 }
      const grow = (count: number, extra: number, texels: number) => rows((count + extra) * texels)
      const nodeRows = grow(counts.node, NEAR_TRIS, 4)
      const triRows = grow(counts.tri, NEAR_TRIS, 3)
      const vertRows = grow(counts.vert, NEAR_VERTS, 1)
      const nodes = new Float32Array(nodeRows * WIDTH * 4)
      const tris = new Float32Array(triRows * WIDTH * 4)
      const verts = new Uint32Array(vertRows * WIDTH * 4)
      nodes.set(p.nodes)
      tris.set(p.tris)
      verts.set(p.verts)
      this.packs = { nodes, tris, verts, base: counts }
      u.uNodes.value = dataTexture(nodes, nodeRows)
      u.uTris.value = dataTexture(tris, triRows)
      u.uVerts.value = dataTexture(verts, vertRows)
      u.uRoot.value = p.root
      this.compile()
      return
    }
    if (msg.type === 'light') {
      if (msg.ticket !== this.litTicket || !this.packs) return
      const { verts } = this.packs
      for (let i = 0; i < msg.light.length; i++) verts[i * 4 + 1] = msg.light[i]
      ;(u.uVerts.value as THREE.Texture).needsUpdate = true
      this.lightReady = true
      this.reset()
      return
    }
    if (msg.ticket !== this.ticket || !this.packs) return
    const { nodes, tris, verts, base } = this.packs
    const near: Pack = msg.pack
    // Far copies of these seats shrink to nothing; the previous ones come back
    if (this.collapsed) this.collapsed.slots.forEach((slot, i) => tris.set(this.collapsed!.backup.subarray(i * 12, i * 12 + 12), slot * 12))
    const backup = new Float32Array(msg.hidden.length * 12)
    msg.hidden.forEach((slot, i) => {
      backup.set(tris.subarray(slot * 12, slot * 12 + 12), i * 12)
      for (let c = 0; c < 3; c++) tris.fill(0, slot * 12 + c * 4, slot * 12 + c * 4 + 3)
    })
    this.collapsed = { slots: msg.hidden, backup }
    const ref = (r: number) => (r >= 0 ? r + base.node : r - base.tri * 8)
    nodes.set(near.nodes, base.node * 16)
    for (let i = 0; i < near.nodes.length; i += 16) {
      nodes[base.node * 16 + i + 3] = ref(near.nodes[i + 3])
      nodes[base.node * 16 + i + 7] = ref(near.nodes[i + 7])
    }
    tris.set(near.tris, base.tri * 12)
    for (let i = 3; i < near.tris.length; i += 4) tris[base.tri * 12 + i] = near.tris[i] + base.vert
    verts.set(near.verts, base.vert * 4)
    u.uNearRoot.value = ref(near.root)
    for (const name of ['uNodes', 'uTris', 'uVerts']) (u[name].value as THREE.Texture).needsUpdate = true
    this.nearReady = true
    this.reset()
  }

  private async compile() {
    try {
      await this.renderer.compileAsync(this.scene, this.camera)
    } catch {
      this.onError()
      return
    }
    this.compiled = true
  }

  // Call when the detailed seats around the viewer change
  setNear(close: number[], middle: number[]) {
    this.nearReady = false
    this.reset()
    const msg: TraceNear = { type: 'near', ticket: ++this.ticket, close: Uint32Array.from(close), middle: Uint32Array.from(middle) }
    this.worker.postMessage(msg)
  }

  // Call when the time of day or the weather changes, before setNear
  setLight(light: MixedLight, lamps: number) {
    this.dim(lamps)
    this.lightReady = false
    this.reset()
    const msg: TraceLight = { type: 'light', ticket: ++this.litTicket, meshes: this.lit.map(m => light.verts[m.name]), light: light.seats, tint: light.tint }
    this.worker.postMessage(msg)
  }

  dim(lamps: number) {
    for (const l of this.lamps) l.at.copy(l.full).multiplyScalar(lamps).setW(1)
  }

  get ready() {
    return this.compiled && this.nearReady && this.lightReady && this.packs !== null && !this.disposed
  }

  setSize(w: number, h: number) {
    if (this.target.width === w && this.target.height === h) return
    this.target.setSize(w, h)
    this.reset()
  }

  reset() {
    this.samples = 0
    this.row = 0
  }

  // Rows below this line already hold one sample more than the others
  get doneRow() {
    return this.row
  }

  // Traces as much as fits in a frame. `lag` is how long the last frame took in milliseconds.
  step(camera: THREE.PerspectiveCamera, lag: number) {
    if (!this.ready || this.samples >= this.settings.samples) return
    const { renderer, target } = this
    const u = this.material.uniforms
    if (this.samples === 0 && this.row === 0) {
      u.uEye.value.copy(camera.position)
      u.uUnproject.value.copy(camera.matrixWorld).multiply(camera.projectionMatrixInverse)
      u.uSize.value.set(target.width, target.height)
      u.uPixelAngle.value = (2 * Math.tan((camera.fov * Math.PI) / 360)) / target.height
    }
    // Keep the page smooth: trace a taller strip while there is time to spare, a thinner one when not
    if (!this.timer.works) {
      if (lag > 45) this.strip = Math.max(0.01, this.strip * 0.7)
      else if (lag < 36) this.strip = Math.min(1, this.strip * 1.12)
    }
    const before = renderer.getRenderTarget()
    const auto = renderer.autoClear
    renderer.autoClear = false
    if (this.samples === 0 && this.row === 0) {
      target.scissorTest = false
      renderer.setRenderTarget(target)
      renderer.setClearColor(0x000000, 0)
      renderer.clear(true, false, false)
    }
    const rows = Math.max(8, Math.ceil(target.height * this.strip))
    const end = Math.min(target.height, this.row + rows)
    target.scissorTest = true
    target.scissor.set(0, this.row, target.width, end - this.row)
    renderer.setRenderTarget(target)
    u.uSample.value = this.samples
    const share = (end - this.row) / target.height
    this.timer.begin()
    renderer.render(this.scene, this.camera)
    this.timer.end(ms => (this.strip = Math.min(1, Math.max(0.01, this.strip * 0.5 + 0.5 * Math.min(this.strip * 2.5, (share * this.settings.budget) / Math.max(ms, 0.05))))))
    this.row = end
    if (end >= target.height) {
      this.row = 0
      this.samples++
    }
    target.scissorTest = false
    renderer.setRenderTarget(before)
    renderer.autoClear = auto
  }

  dispose() {
    this.disposed = true
    this.worker.terminate()
    for (const name of ['uNodes', 'uTris', 'uVerts', 'uLights', 'uGrid', 'uSpots']) (this.material.uniforms[name].value as THREE.Texture | null)?.dispose()
    this.material.dispose()
    this.quad.geometry.dispose()
    this.target.dispose()
    this.packs = null
  }
}
