// GLSL shared by the normal renderer and by the ray tracer, so both draw the same stadium.

// Material kinds the shaders tell apart
export const KIND = {
  plain: 0,
  concrete: 1,
  grass: 2,
  track: 3,
  slat: 4,
  screen: 5,
  ribbon: 6,
  boards: 7,
  lamp: 8,
  glow: 9,
  seat: 10,
  glass: 11,
  net: 12,
  paving: 13,
} as const

export type Surface = { kind: number; rough: number; metal: number }

// Look of each material named in scene.py. Colours come with the model.
export const SURFACES: Record<string, Surface> = {
  concrete: { kind: KIND.concrete, rough: 0.62, metal: 0 },
  step: { kind: KIND.concrete, rough: 0.6, metal: 0 },
  soffit: { kind: KIND.concrete, rough: 0.85, metal: 0 },
  nosing: { kind: KIND.plain, rough: 0.6, metal: 0 },
  fascia: { kind: KIND.plain, rough: 0.28, metal: 0 },
  panel: { kind: KIND.plain, rough: 0.6, metal: 0 },
  deck: { kind: KIND.plain, rough: 0.55, metal: 0 },
  steel: { kind: KIND.plain, rough: 0.4, metal: 0 },
  metal: { kind: KIND.plain, rough: 0.3, metal: 1 },
  black: { kind: KIND.plain, rough: 0.45, metal: 0 },
  dark: { kind: KIND.plain, rough: 0.8, metal: 0 },
  paving: { kind: KIND.paving, rough: 0.7, metal: 0 },
  slat: { kind: KIND.slat, rough: 0.34, metal: 1 },
  track: { kind: KIND.track, rough: 0.7, metal: 0 },
  white: { kind: KIND.plain, rough: 0.35, metal: 0 },
  cushion: { kind: KIND.plain, rough: 0.5, metal: 0 },
  seat: { kind: KIND.seat, rough: 0.25, metal: 0 },
  grass: { kind: KIND.grass, rough: 0.62, metal: 0 },
}

// The LED ring is one loop of this many metres, cut into four equal pictures (one per side);
// show.ts draws what runs on it
export const SCREEN_LOOP = 372.3
export const SCREEN_TILE = SCREEN_LOOP / 4
export const SCREEN_TALL = 11
export const SIDE_TALL = 6.5
export const BOARD_TILE = 48
export const BOARD_TALL = 0.94

export const COMMON = /* glsl */ `
  #define PI 3.14159265359
  #define GRASS_GLOSS 0.26
  uniform float uLightMax, uGamma, uExposure, uTime, uLed, uWet;
  uniform sampler2D uEnv, uSky, uGrass, uShow, uBoards;
  uniform highp sampler2DArray uSkins; // together, because a shader may only use 16 pictures
  #define CONCRETE_SKIN 0.0
  #define WEAR_SKIN 1.0
  #define TURF_SKIN 2.0
  uniform vec4 uHaze; // colour, and how much of it a metre adds

  vec3 decodeLight(vec3 c) { return pow(c, vec3(uGamma)) * uLightMax; }

  // Direction to the equirectangular mapping Blender uses (middle column looks south)
  vec2 panoramaUv(vec3 d) {
    return vec2(0.5 - atan(-d.z, d.x) / (2.0 * PI), asin(clamp(d.y, -1.0, 1.0)) / PI + 0.5);
  }
  // The sky picture holds the upper half only; what lies below the horizon is dim ground
  vec3 skyColour(vec3 d, float lod) {
    float up = asin(clamp(d.y, -1.0, 1.0)) / (0.5 * PI);
    vec3 c = textureLod(uSky, vec2(panoramaUv(d).x, max(up, 0.003)), lod).rgb;
    return mix(c, c * 0.12, smoothstep(0.0, -0.05, up));
  }
  // How blurred a panorama looks in a surface this rough: the width of its highlight in texels
  float blurOf(sampler2D t, float rough) { return log2(max(1.0, rough * rough * 0.25 * float(textureSize(t, 0).x))); }
  vec3 envColour(vec3 d, float rough) { return textureLod(uEnv, panoramaUv(d), blurOf(uEnv, rough)).rgb; }

  float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }
  float valueNoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1, 0)), f.x), mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), f.x), f.y);
  }

  // How much of a pixel this wide is covered by a line of half width hw, d away from it
  float covered(float d, float hw, float px) {
    px = max(px, 1e-4);
    return clamp((min(d + px * 0.5, hw) - max(d - px * 0.5, -hw)) / px, 0.0, 1.0);
  }
  float within(float v, float limit, float px) { return clamp((limit - v) / max(px, 1e-4) + 0.5, 0.0, 1.0); }

  // A tiling picture. The smooth place steers the blur where the real one jumps; the ray tracer has no
  // neighbouring pixels to ask and goes by the size of its own.
  float lodOf(float size, vec2 foot) { return log2(max(length(foot) * 0.7 * size, 1.0)); }
  vec3 grassTile(vec2 at, vec2 smoothAt, vec2 foot) {
    #ifdef HAS_DERIVATIVES
      return texture2DGradEXT(uGrass, at, dFdx(smoothAt), dFdy(smoothAt)).rgb;
    #else
      return textureLod(uGrass, at, lodOf(float(textureSize(uGrass, 0).x), foot)).rgb;
    #endif
  }
  vec3 tiled(float layer, vec2 at, vec2 smoothAt, vec2 foot) {
    #ifdef HAS_DERIVATIVES
      return textureGrad(uSkins, vec3(at, layer), dFdx(smoothAt), dFdy(smoothAt)).rgb;
    #else
      return textureLod(uSkins, vec3(at, layer), lodOf(float(textureSize(uSkins, 0).x), foot)).rgb;
    #endif
  }

  // Concrete: q runs over the surface in metres, up is 1 on floors. Bump comes back as a tilt.
  void concreteSkin(vec2 q, bool floor_, vec2 foot, inout vec3 albedo, inout float rough, out vec2 bump) {
    vec3 near = tiled(CONCRETE_SKIN, q * 0.62, q * 0.62, foot * 0.62);
    float broad = tiled(CONCRETE_SKIN, q * 0.071 + 0.37, q * 0.071, foot * 0.071).b;
    vec3 wear = tiled(WEAR_SKIN, q * 0.23, q * 0.23, foot * 0.23);
    albedo *= (0.52 + 0.96 * near.b) * (0.62 + 0.76 * broad);
    float dirt = smoothstep(0.42, 0.85, wear.g);
    if (floor_) albedo *= mix(vec3(1.10), vec3(0.66, 0.64, 0.61), dirt);
    else albedo *= (0.70 + 0.60 * wear.r) * mix(1.06, 0.80, dirt);
    // Feet have polished the clean parts
    rough = clamp(rough + (0.5 - near.b) * 0.5 + (dirt - 0.35) * 0.3, 0.3, 1.0);
    bump = near.rg - 0.5;
  }

  // No two seats have seen the same sun, and some have been replaced
  vec3 seatTint(vec3 blue, float seed) {
    float age = fract(seed * 17.31);
    vec3 c = blue * vec3(0.74, 0.88, 1.10) * (0.84 + 0.30 * seed);
    c = mix(c, c * 1.15 + dot(c, vec3(0.3333)) * 0.28, smoothstep(0.55, 1.0, age));
    return age < 0.045 ? c * 0.62 : c;
  }
  // Moulded plastic close by: grain that breaks up reflections, scratches, dust on top. q in metres.
  void seatSkin(vec2 q, float seed, float up, float away, vec2 foot, inout vec3 albedo, inout float rough, out vec2 bump) {
    float near = 1.0 - smoothstep(4.0, 12.0, away);
    vec2 at = q + seed * vec2(37.1, 91.7);
    float mark = tiled(WEAR_SKIN, at * 2.0, q * 2.0, foot * 2.0).b - 0.5, dust = tiled(WEAR_SKIN, at * 1.7, q * 1.7, foot * 1.7).g;
    bump = (tiled(CONCRETE_SKIN, at * 2.3, q * 2.3, foot * 2.3).rg - 0.5) * near;
    dust = smoothstep(0.40, 0.90, dust) * (0.25 + 0.75 * max(up, 0.0));
    albedo *= 1.0 + 0.9 * mark * near;
    albedo = mix(albedo, vec3(0.085, 0.105, 0.150), clamp(0.12 * dust + 0.6 * max(mark - 0.14, 0.0) * near, 0.0, 0.5));
    rough = clamp(rough + mark * 0.35 * near + dust * 0.22, 0.2, 0.9);
  }

  // White markings of a 105 x 68 m pitch. p = metres (x south, y west), foot = pixel size on the grass
  float pitchLines(vec2 p, vec2 foot) {
    const float H = 0.06;
    vec2 a = abs(p);
    float r = length(foot) * 0.75;
    float ink = 0.0;
    ink = max(ink, covered(a.x - 52.44, H, foot.x) * within(a.y, 34.0, foot.y));
    ink = max(ink, covered(a.y - 33.94, H, foot.y) * within(a.x, 52.5, foot.x));
    ink = max(ink, covered(a.x, H, foot.x) * within(a.y, 34.0, foot.y));
    ink = max(ink, covered(length(p) - 9.15, H, r));
    ink = max(ink, within(length(p), 0.12, r));
    ink = max(ink, covered(a.x - 36.0, H, foot.x) * within(a.y, 20.16, foot.y));
    ink = max(ink, covered(a.y - 20.16, H, foot.y) * within(abs(a.x - 44.25), 8.25, foot.x));
    ink = max(ink, covered(a.x - 47.0, H, foot.x) * within(a.y, 9.16, foot.y));
    ink = max(ink, covered(a.y - 9.16, H, foot.y) * within(abs(a.x - 49.75), 2.75, foot.x));
    float d = length(vec2(a.x - 41.5, p.y));
    ink = max(ink, within(d, 0.12, r));
    ink = max(ink, covered(d - 9.15, H, r) * within(a.x, 36.0, foot.x));
    ink = max(ink, covered(length(vec2(a.x - 52.5, a.y - 34.0)) - 1.0, H, r) * within(a.x, 52.5, foot.x) * within(a.y, 34.0, foot.y));
    return ink;
  }

  // Mown grass: bands rolled in opposite directions look light or dark depending on where you stand
  vec3 grassColour(vec2 p, vec3 view, vec2 foot) {
    float inside = within(abs(p.x), 52.5, foot.x) * within(abs(p.y), 34.0, foot.y);
    // No mower drives a perfectly straight line
    float bx = smoothstep(-0.02, 0.02, sin((p.x + 52.5 + (valueNoise(p * vec2(6.0, 1.3)) - 0.5) * 0.09) * PI / 5.25)) * 2.0 - 1.0;
    float dir = bx < 0.0 ? -1.0 : 1.0;
    float by = smoothstep(-0.02, 0.02, sin((p.y + 34.0) * PI / 5.667)) * 2.0 - 1.0;
    float f = length(foot);
    bx *= 1.0 - smoothstep(2.0, 6.0, foot.x);
    by *= 1.0 - smoothstep(2.0, 6.0, foot.y);
    // Blades lean along the mower's path, so the sheen turns with the direction you look from
    vec2 look = normalize(view.xz + 1e-4);
    float sheen = bx * (0.55 + 0.75 * look.y * look.y) + by * 0.42 * (0.4 + 0.9 * look.x * look.x);
    sheen *= inside;
    vec3 col = mix(vec3(0.030, 0.080, 0.015), vec3(0.055, 0.126, 0.026), 0.5 + 0.40 * sheen);
    // Turf from hand to metre scale: clumps, drier patches, scuffs
    vec3 m = tiled(TURF_SKIN, p / 20.0, p / 20.0, foot / 20.0);
    float broad = m.r;
    #ifndef SIMPLE
      mat2 turned = mat2(0.8, 0.6, -0.6, 0.8);
      vec3 m2 = tiled(TURF_SKIN, turned * p / 6.7, turned * p / 6.7, foot / 6.7);
      m = vec3(m.r + (m2.r - 0.5) * 0.75, mix(m.g, m2.g, 0.35), max(m.b, m2.b * 0.7));
    #endif
    col *= 1.0 + 1.15 * (m.r - 0.5);
    col = mix(col, col * vec3(1.5, 1.08, 0.8), clamp(0.25 + 1.6 * (m.g - 0.5), 0.0, 0.8));
    col = mix(col, vec3(0.105, 0.095, 0.050), m.b * 0.4 * inside);
    // The blades. They lie the way the mower went, so the picture turns with every band.
    vec2 lie = vec2(p.x, p.y * dir) / 2.4;
    vec3 blades = grassTile(lie, p / 2.4, foot / 2.4) * 4.0;
    #ifndef SIMPLE
      // A second one, turned, takes over in patches: no repeat to be seen
      vec2 lie2 = turned * vec2(p.x, p.y * dir) / 2.9 + 0.37;
      blades = mix(blades, grassTile(lie2, p / 2.9, foot / 2.9) * 4.0, smoothstep(0.42, 0.58, m2.g));
    #endif
    float blade = blades.g - 1.0;
    col *= mix(vec3(1.0), blades, 0.85);
    // Worn, drier turf in the goal mouths and round the penalty spots
    vec2 a = abs(p);
    float worn = exp(-dot(vec2(a.x - 50.6, p.y) / vec2(1.6, 3.2), vec2(a.x - 50.6, p.y) / vec2(1.6, 3.2)))
      + 0.5 * exp(-dot(vec2(a.x - 41.5, p.y), vec2(a.x - 41.5, p.y)) * 0.9);
    col = mix(col, vec3(0.115, 0.135, 0.050), clamp(worn * (0.25 + 0.35 * broad), 0.0, 0.45));
    return mix(col, vec3(0.66, 0.68, 0.64) * (1.0 + 0.35 * clamp(blade, -1.0, 1.0)), pitchLines(p, foot) * clamp(0.90 + 0.25 * blade, 0.55, 0.96));
  }

  // The strip between the grass and the stands: turf edge, then blue
  vec3 trackColour(vec2 p, vec3 blue, vec2 foot) {
    float grain = valueNoise(p * 6.0) * 0.25 + valueNoise(p * 0.7) * 0.2;
    return blue * (0.8 + grain);
  }

  // Light-emitting dots, which only show from close by
  float dots(vec2 uv, float pitch) {
    #ifdef HAS_DERIVATIVES
      vec2 q = uv / pitch, w = fwidth(q);
      float far = smoothstep(0.25, 0.8, max(w.x, w.y));
      if (far >= 1.0) return 1.0;
      vec2 g = fract(q) - 0.5;
      return mix(2.1 * smoothstep(0.46, 0.30, length(g)), 1.0, far);
    #else
      return 1.0;
    #endif
  }
  vec3 shown(sampler2D t, vec2 at, vec2 smoothAt) {
    #ifdef HAS_DERIVATIVES
      vec3 c = texture2DGradEXT(t, at, dFdx(smoothAt), dFdy(smoothAt)).rgb;
    #else
      vec3 c = textureLod(t, at, 0.0).rgb;
    #endif
    return pow(c, vec3(2.2));
  }
  vec3 screenColour(vec2 uv) {
    const float T = ${SCREEN_TILE.toFixed(3)};
    const float TALL = ${(SIDE_TALL + SCREEN_TALL).toFixed(1)};
    float x = fract(uv.x / T + 0.5);
    // The two sides show a 6.5 m tall picture, the two ends an 11 m one; both sit in one texture
    float end = mod(floor(uv.x / T + 0.5), 2.0);
    vec3 c = shown(uShow, vec2(x, 1.0 - (uv.y + end * ${SIDE_TALL.toFixed(1)}) / TALL), vec2(uv.x / T, -uv.y / TALL));
    if (end < 0.5 && uv.y > ${SIDE_TALL.toFixed(1)}) c = vec3(0.0);
    // Cabinets are never matched perfectly
    float cabinet = 0.965 + 0.07 * hash12(floor(uv / vec2(1.0, 0.5)));
    return (c * 2.7 * cabinet + 0.004) * dots(uv, 0.02);
  }
  vec3 boardColour(vec2 uv) {
    vec2 at = vec2(uv.x / ${BOARD_TILE.toFixed(1)}, 1.0 - uv.y / ${BOARD_TALL.toFixed(2)});
    return (shown(uBoards, vec2(fract(at.x), at.y), at) * 2.1 + 0.004) * dots(uv, 0.016);
  }
  vec3 ledColour(int kind, vec2 uv) { return (kind == ${KIND.screen} ? screenColour(uv) : boardColour(uv)) * uLed; }

  // Grazing reflections, and how much a rough surface returns of the light around it
  vec3 fresnel(float c, vec3 f0, float rough) {
    return f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(clamp(1.0 - c, 0.0, 1.0), 5.0);
  }
  vec3 envBrdf(vec3 f0, float rough, float c) {
    vec4 r = rough * vec4(-1, -0.0275, -0.572, 0.022) + vec4(1, 0.0425, 1.04, -0.04);
    float a = min(r.x * r.x, exp2(-9.28 * c)) * r.x + r.y;
    vec2 ab = vec2(-1.04, 1.04) * a + r.zw;
    return f0 * ab.x + ab.y;
  }

  // Air between the camera and the far stand (hardly any in the view from above)
  vec3 withHaze(vec3 col, float dist) {
    return mix(col, uHaze.rgb, 1.0 - exp(-max(0.0, dist - 6.0) * uHaze.a));
  }

  // Rain falls through the open roof and is blown a little under its edge
  float wetness(vec3 p) {
    vec2 q = abs(p.xz) - vec2(56.9, 37.9) + 8.4;
    float out_ = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - 8.4;
    return uWet * (1.0 - smoothstep(-1.0, 5.0, out_ + valueNoise(p.xz * 0.6) * 2.0)) * step(p.y, 30.0);
  }
`

// The sun: its shadows come from a depth picture taken from the sun's side
export const SUN = /* glsl */ `
  uniform highp sampler2D uShadow;
  uniform mat4 uShadowView; // world to the picture: 0..1 across, 0..1 in depth
  uniform vec3 uShadowSize; // one texel and one metre in the picture, and its depth in metres
  uniform vec3 uSunDir, uSunLight; // light in the units of the baked light
  float shade(vec2 uv, float z) {
    // Four texels, blended by where the point falls between them
    vec2 at = uv / uShadowSize.x - 0.5, f = fract(at);
    vec2 base = (floor(at) + 0.5) * uShadowSize.x;
    vec4 d = vec4(textureLod(uShadow, base, 0.0).r, textureLod(uShadow, base + vec2(uShadowSize.x, 0.0), 0.0).r,
      textureLod(uShadow, base + vec2(0.0, uShadowSize.x), 0.0).r, textureLod(uShadow, base + uShadowSize.xx, 0.0).r);
    vec4 lit = step(vec4(z), d);
    return mix(mix(lit.x, lit.y, f.x), mix(lit.z, lit.w, f.x), f.y);
  }
  vec3 sunPlace(vec3 p) { return (uShadowView * vec4(p, 1.0)).xyz; }
  bool sunUp() { return uSunLight.r > 0.0; }
  // Lit or not, without soft edges: good enough for light that has bounced and for dust in the air
  float sunHard(vec3 p) {
    vec3 q = sunPlace(p);
    return all(lessThan(abs(q.xy - 0.5), vec2(0.5))) ? step(q.z, textureLod(uShadow, q.xy, 0.0).r) : 1.0;
  }
  float sunSoft(vec3 p, vec3 n, float spin) {
    float lean = max(dot(n, uSunDir), 0.0);
    vec3 q = sunPlace(p + n * (0.035 + 0.06 * (1.0 - lean)) + uSunDir * 0.03);
    if (any(greaterThan(abs(q.xy - 0.5), vec2(0.499)))) return 1.0;
    float turn = spin * 6.2831853;
    #ifdef SUN_WIDTH
      // The sun is a disc: the further away the edge that casts the shadow, the softer it falls
      float reach = 0.55 * uShadowSize.y, near = 0.0, found = 0.0;
      for (int k = 0; k < 14; k++) {
        float r = sqrt((float(k) + 0.5) / 14.0), a = float(k) * 2.3999632 + turn;
        float d = textureLod(uShadow, q.xy + vec2(cos(a), sin(a)) * r * reach, 0.0).r;
        if (d < q.z) { near += d; found += 1.0; }
      }
      if (found < 0.5) return 1.0;
      float wide = clamp((q.z - near / found) * uShadowSize.z * 0.0047 * SUN_WIDTH, 0.02, 0.6) * uShadowSize.y;
      wide = max(wide, uShadowSize.x * 0.8);
      const int TAPS = 22;
    #else
      float wide = max(0.09 * uShadowSize.y, uShadowSize.x);
      const int TAPS = SUN_TAPS;
    #endif
    float sum = 0.0;
    for (int k = 0; k < TAPS; k++) {
      float r = sqrt((float(k) + 0.5) / float(TAPS)), a = float(k) * 2.3999632 + turn;
      sum += shade(q.xy + vec2(cos(a), sin(a)) * r * wide, q.z);
    }
    return sum / float(TAPS);
  }
  float spinAt(vec2 pixel) { return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715)))); }

  // Everything a surface sends to the eye: the stored light, the sun and what it mirrors.
  // The path tracer uses this too, to know what the plain picture shows.
  vec3 shadeSurface(vec3 n, vec3 v, vec3 albedo, float rough, float metal, vec3 light, float sun, float gloss, bool outside, float height) {
    float c = clamp(dot(n, v), 0.0, 1.0);
    vec3 f0 = mix(vec3(0.04), albedo, metal), r = reflect(-v, n), mirror;
    float open = 0.9;
    if (outside) mirror = skyColour(r, blurOf(uSky, rough));
    else {
      mirror = envColour(r, rough);
      // Hidden corners reflect little: the stored light says how open a place is
      open = clamp(dot(light, vec3(0.45)) * 1.4 + 0.04, 0.0, 1.0);
      // That picture was taken over the pitch, but what lies below a railing is concrete
      mirror = mix(mirror, light * 0.3, smoothstep(0.08, -0.35, r.y) * smoothstep(0.5, 3.0, height));
    }
    vec3 colour = mirror * envBrdf(f0, rough, c) * open * gloss + albedo * light * mix(1.0, 0.35, metal);
    if (sun > 0.0) {
      float nl = max(dot(n, uSunDir), 0.0), a = max(rough * rough, 0.02);
      vec3 h = normalize(v + uSunDir);
      float nh = max(dot(n, h), 0.0), d = nh * nh * (a * a - 1.0) + 1.0, nv = max(c, 0.05);
      float g = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a * a) + a * a) + nv * sqrt(nl * nl * (1.0 - a * a) + a * a), 1e-3);
      vec3 shine = (f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0)) * min(a * a / (d * d) * g, 24.0);
      colour += uSunLight * sun * nl * (albedo * (1.0 - metal) + shine * gloss);
    }
    return colour;
  }
`

// Filmic curve (AgX) with a little extra contrast, straight to display values
export const TONE = /* glsl */ `
  vec3 toDisplay(vec3 c) {
    const mat3 IN = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
      0.0784335999999992, 0.878468636469772, 0.0784336,
      0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 OUT = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
      -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
      -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    c = IN * max(c, vec3(1e-6));
    c = (clamp(log2(c), -12.47393, 4.026069) + 12.47393) / 16.5;
    vec3 x2 = c * c, x4 = x2 * x2;
    c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
    c = pow(max(c, 0.0), vec3(1.19));
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = l + 1.14 * (c - l);
    return clamp(OUT * c, 0.0, 1.0);
  }
`

const OUTPUT = /* glsl */ `
  #ifdef TO_SCREEN
    colour = toDisplay(colour * uExposure);
    colour += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;
  #endif
  gl_FragColor = vec4(colour, 1.0);
`

// ------------------------------------------------------------------ fixed geometry

export const STATIC_VERTEX = /* glsl */ `
  uniform float uGamma, uLightMax;
  attribute vec3 aLight;
  attribute vec2 aLightUv, aUv;
  varying vec3 vPos;
  centroid varying vec3 vNormal, vLight;
  centroid varying vec2 vLightUv;
  varying vec2 vUv2;
  void main() {
    vPos = position;
    vNormal = normal;
    #ifdef VERTEX_LIGHT
      vLight = pow(aLight, vec3(uGamma)) * uLightMax;
    #endif
    vLightUv = aLightUv;
    vUv2 = aUv;
    gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0);
  }
`

export const STATIC_FRAGMENT = /* glsl */ `
  #define HAS_DERIVATIVES
  ${COMMON}
  ${SUN}
  ${TONE}
  uniform vec3 uAlbedo;
  uniform float uRough, uMetal, uCut;
  uniform int uKind;
  uniform sampler2D uLightMap;
  varying vec3 vPos;
  centroid varying vec3 vNormal, vLight;
  centroid varying vec2 vLightUv;
  varying vec2 vUv2;

  void main() {
    #ifdef CUT
      if (vPos.y > uCut) discard;
    #endif
    vec3 toEye = cameraPosition - vPos;
    float dist = length(toEye);
    vec3 V = toEye / dist;
    vec3 colour;
    #if defined(LED)
      colour = ledColour(uKind, vUv2);
      if (!gl_FrontFacing) colour = vec3(0.006); // the back of the panels
    #elif defined(LAMP)
      colour = uAlbedo;
    #else
      vec3 N = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
      #if defined(VERTEX_LIGHT)
        vec3 light = vLight;
      #else
        vec3 light = decodeLight(texture2D(uLightMap, vLightUv).rgb);
      #endif
      vec3 albedo = uAlbedo;
      float rough = uRough;
      #if defined(GRASS)
        vec2 foot = max(fwidth(vPos.xz), 1e-4);
        albedo = grassColour(vPos.xz, V, foot);
      #elif defined(TRACK)
        albedo = trackColour(vPos.xz, uAlbedo, fwidth(vPos.xz));
      #elif defined(CONCRETE)
        #ifdef VERTEX_LIGHT
          float along = dot(vPos.xz, vec2(N.z, -N.x));
        #else
          float along = vLightUv.x * 480.0;
        #endif
        vec2 q = abs(N.y) > 0.5 ? vPos.xz : vec2(along, vPos.y);
        vec2 bump;
        concreteSkin(q, abs(N.y) > 0.5, vec2(0.0), albedo, rough, bump);
        light *= 1.0 + bump.x * 0.9 + bump.y * 0.5;
      #elif defined(PAVING)
        vec2 cell = vPos.xz / 1.2;
        vec2 g = abs(fract(cell) - 0.5);
        float px = max(fwidth(cell.x), fwidth(cell.y));
        float joint = smoothstep(0.5 - 0.02 - px, 0.5 - 0.005, max(g.x, g.y)) * (1.0 - smoothstep(0.1, 0.6, px));
        albedo *= (0.8 + 0.4 * hash12(floor(cell)) * (1.0 - smoothstep(0.3, 1.5, px))) * (1.0 - 0.5 * joint);
        albedo *= exp(-max(0.0, length(vPos.xz) - 130.0) * 0.012);
      #elif defined(SLAT)
        // Panel joints every few metres along each slat
        float seam = fract(vUv2.x / 4.2);
        float px = fwidth(vUv2.x) / 4.2;
        albedo *= 1.0 - 0.6 * covered(min(seam, 1.0 - seam), 0.006, px);
        albedo *= 0.88 + 0.24 * hash12(vec2(floor(vUv2.x / 4.2), floor(vPos.y * 0.7)));
      #endif
      float gloss = 1.0;
      #ifdef GRASS
        gloss = GRASS_GLOSS;
      #endif
      #if defined(GRASS) || defined(TRACK) || defined(CONCRETE)
        if (uWet > 0.0 && N.y > 0.5) {
          float wet = wetness(vPos);
          float pool = smoothstep(0.45, 0.75, valueNoise(vPos.xz * 0.55) * 0.7 + valueNoise(vPos.xz * 2.1) * 0.3);
          #ifdef GRASS
            albedo *= 1.0 - 0.32 * wet;
            gloss = mix(gloss, 0.55, wet);
            rough = mix(rough, 0.42, wet);
          #else
            albedo *= 1.0 - 0.5 * wet;
            rough = mix(rough, mix(0.34, 0.06, pool), wet);
          #endif
        }
      #endif
      float sun = 0.0;
      if (sunUp() && dot(N, uSunDir) > 0.0) sun = sunSoft(vPos, N, spinAt(gl_FragCoord.xy));
      #if defined(SLAT) || defined(PAVING)
        colour = shadeSurface(N, V, albedo, rough, uMetal, light, sun, gloss, true, vPos.y);
      #elif defined(GRASS)
        colour = shadeSurface(N, V, albedo, rough, uMetal, light, sun, gloss, false, 0.0);
      #else
        colour = shadeSurface(N, V, albedo, rough, uMetal, light, sun, gloss, false, vPos.y);
      #endif
    #endif
    #ifndef NO_HAZE
      colour = withHaze(colour, dist * (1.0 - 0.8 * smoothstep(40.0, 80.0, cameraPosition.y)));
    #endif
    ${OUTPUT}
  }
`

// ------------------------------------------------------------------ seen from the sun

export const SHADOW_STATIC_VERTEX = /* glsl */ `
  void main() { gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }
`
export const SHADOW_SEAT_VERTEX = /* glsl */ `
  attribute vec4 aPlace;
  void main() {
    vec3 back = vec3(cos(aPlace.w), 0.0, -sin(aPlace.w)), right = vec3(back.z, 0.0, -back.x);
    gl_Position = projectionMatrix * viewMatrix * vec4(aPlace.xyz + right * position.x + vec3(0, position.y, 0) + back * position.z, 1.0);
  }
`
export const SHADOW_FRAGMENT = /* glsl */ `
  void main() { gl_FragColor = vec4(1.0); }
`

// ------------------------------------------------------------------ see-through parts

export const GLASS_FRAGMENT = /* glsl */ `
  #define HAS_DERIVATIVES
  ${COMMON}
  ${TONE}
  uniform int uKind;
  varying vec3 vPos;
  centroid varying vec3 vNormal, vLight;
  centroid varying vec2 vLightUv;
  varying vec2 vUv2;
  void main() {
    vec3 V = normalize(cameraPosition - vPos);
    vec3 N = normalize(vNormal);
    if (dot(N, V) < 0.0) N = -N;
    vec3 colour;
    float alpha;
    if (uKind == ${KIND.net}) {
      vec2 cell = vUv2 / 0.12;
      vec2 px = max(fwidth(cell), 1e-4);
      vec2 g = abs(fract(cell + 0.5) - 0.5);
      alpha = max(covered(g.x, 0.018, px.x), covered(g.y, 0.018, px.y));
      alpha = mix(alpha, 0.09, smoothstep(0.5, 1.4, max(px.x, px.y)));
      colour = vec3(0.85);
    } else {
      float f = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
      colour = envColour(reflect(-V, N), 0.02) * f / max(f, 0.05);
      alpha = max(f, 0.05);
    }
    #ifdef TO_SCREEN
      colour = toDisplay(colour * uExposure);
    #endif
    gl_FragColor = vec4(colour, alpha);
  }
`

// ------------------------------------------------------------------ seats

export const SEAT_VERTEX = /* glsl */ `
  uniform float uGamma, uLightMax, uHot, uPicked, uStandMark;
  attribute float aSection;
  attribute vec4 aPlace;   // position, heading away from the pitch
  attribute vec4 aLightA;  // light on the six zones, then the share of red and green
  attribute vec4 aLightB;
  attribute vec3 aZoneA, aZoneB;
  attribute float aAo, aPart;
  varying vec3 vPos;
  centroid varying vec3 vNormal, vLight;
  varying vec3 vLocal;
  varying float vPart, vSeed, vMark;
  void main() {
    vec3 back = vec3(cos(aPlace.w), 0.0, -sin(aPlace.w));
    vec3 right = vec3(back.z, 0.0, -back.x);
    vPos = aPlace.xyz + right * position.x + vec3(0, position.y, 0) + back * position.z;
    vNormal = right * normal.x + vec3(0, normal.y, 0) + back * normal.z;
    vec3 a = pow(aLightA.xyz, vec3(uGamma)), b = pow(vec3(aLightA.w, aLightB.xy), vec3(uGamma));
    float lum = (dot(a, aZoneA) + dot(b, aZoneB)) * uLightMax * aAo * (255.0 / 127.0);
    vLight = vec3(aLightB.zw, 1.0 - aLightB.z - aLightB.w) * 3.0 * lum;
    vPart = aPart * 255.0;
    vMark = max(uStandMark, max(1.0 - min(abs(aSection - uHot), 1.0), 0.7 * (1.0 - min(abs(aSection - uPicked), 1.0))));
    vLocal = position;
    vSeed = fract(sin(dot(aPlace.xz, vec2(12.9898, 78.233))) * 43758.5453);
    gl_Position = projectionMatrix * viewMatrix * vec4(vPos, 1.0);
  }
`

export const SEAT_FRAGMENT = /* glsl */ `
  #define HAS_DERIVATIVES
  ${COMMON}
  ${SUN}
  ${TONE}
  uniform vec3 uAlbedo;
  uniform float uRough, uDim;
  varying vec3 vPos;
  centroid varying vec3 vNormal, vLight;
  varying vec3 vLocal;
  varying float vPart, vSeed, vMark;
  void main() {
    vec3 toEye = cameraPosition - vPos;
    float dist = length(toEye);
    vec3 V = toEye / dist;
    vec3 N = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 albedo = seatTint(uAlbedo, vSeed);
    float rough = uRough;
    #ifdef NEAR_SEAT
      if (vPart > 1.5) albedo = vec3(0.72);
      else if (vPart > 0.5) { albedo = vec3(0.10, 0.105, 0.11); rough = 0.35; }
      else {
        bool flat_ = abs(N.y) > 0.6;
        vec2 bump;
        seatSkin(flat_ ? vLocal.xz : vLocal.xy, vSeed, N.y, dist, vec2(0.0), albedo, rough, bump);
        vec3 tx = normalize(flat_ ? vec3(1, 0, 0) : vec3(N.z, 0, -N.x));
        N = normalize(N + (tx * bump.x + cross(N, tx) * bump.y) * 0.35);
      }
    #endif
    float sun = 0.0;
    if (sunUp() && dot(N, uSunDir) > 0.0) sun = sunSoft(vPos, N, spinAt(gl_FragCoord.xy));
    vec3 colour = shadeSurface(N, V, albedo, rough, 0.0, vLight, sun, 1.0, false, 0.0);
    colour *= uDim;
    colour += vMark * (vec3(0.03, 0.30, 0.36) * (0.35 + 0.65 * max(N.y, 0.0)) + vec3(0.02, 0.09, 0.11));
    #ifndef NO_HAZE
      colour = withHaze(colour, dist * (1.0 - 0.8 * smoothstep(40.0, 80.0, cameraPosition.y)));
    #endif
    ${OUTPUT}
  }
`

// ------------------------------------------------------------------ sky

export const SKY_VERTEX = /* glsl */ `
  varying vec3 vDir;
  void main() {
    vDir = position;
    vec4 p = projectionMatrix * mat4(mat3(viewMatrix)) * vec4(position, 1.0);
    gl_Position = p.xyww;
  }
`
export const SKY_FRAGMENT = /* glsl */ `
  ${COMMON}
  ${TONE}
  uniform vec3 uSunDir, uSunLight;
  uniform float uSkyBlur;
  varying vec3 vDir;
  void main() {
    vec3 d = normalize(vDir);
    vec3 colour = skyColour(d, uSkyBlur);
    if (uSunLight.r > 0.0) {
      // The sun's disc, twice its real size as a camera's glare makes it, and the glow round it
      float a = acos(clamp(dot(d, uSunDir), -1.0, 1.0));
      colour += uSunLight * (30.0 * smoothstep(0.0095, 0.0075, a) + 1.2 * exp(-a * 42.0) + 0.16 * exp(-a * 9.0));
    }
    #ifndef NO_HAZE
      colour = mix(colour, uHaze.rgb, 1.0 - exp(-uHaze.a * 120.0 / max(d.y + 0.15, 0.15)));
    #endif
    ${OUTPUT}
  }
`
