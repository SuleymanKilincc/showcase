// What each sky is made of. Light is in the units of sky_air.py, so clouds and air match.
const mul = (v, k) => v.map((x, i) => x * (Array.isArray(k) ? k[i] : k))
const flip = d => [d[0], d[2], d[1]] // Blender's x, y, z to the renderer's x, up, y

export function jobs(air) {
  const out = []
  const PARTLY = { uBase: 1500, uTop: 3700, uDense: 0.021, uCover: 0.50, uSoft: 0.05, uFar: 60000, uKindMix: 0, uCirrus: 0.35 }
  const CLEAR = { uBase: 1500, uTop: 1600, uDense: 0, uCover: 0, uSoft: 0, uFar: 0, uKindMix: 0, uCirrus: 0.5 }
  const none = { uGlow: [0, 0, 0], uGlowEdge: 0.02, uStars: 0, uMoon: [0, 1, 0], uMoonLight: 0 }
  // Which patch of the endless cloud field drifts over the stadium (none hides the sun), and how full it is
  const fields = { morning: [0.29, 0.47], noon: [0.37, 0.52], golden: [0.74, 0.50], dusk: [0.91, 0.53], night: [0.13, 0.50] }
  for (const [name, [seed, cover]] of Object.entries(fields)) {
    let light
    if (name === 'dusk') {
      // The sun is down: what is left comes from the red band in the west and the lit city below
      light = { uSun: norm([air.dusk.dir[0], 0.05, air.dusk.dir[1]]), uSunLight: [0.62, 0.20, 0.10], uSkyLight: mul(air.dusk.sky, 1.0), uGroundLight: [0.05, 0.035, 0.025], uGlow: [0.75, 0.22, 0.12] }
    } else if (name === 'night') {
      light = { uSun: norm([0.45, 0.75, 0.5]), uSunLight: [0.030, 0.040, 0.062], uSkyLight: [0.006, 0.010, 0.022], uGroundLight: [0.17, 0.115, 0.080] }
    } else {
      const a = air[name]
      const ground = mul(a.sun.map((s, i) => s * a.dir[2] + a.sky[i]), [0.17, 0.165, 0.15])
      light = { uSun: flip(a.dir), uSunLight: a.sun, uSkyLight: a.sky, uGroundLight: ground }
    }
    const extra = name === 'night' ? { uStars: 0.05, uMoon: norm([0.62, 0.66, 0.42]), uMoonLight: 0.2 } : {}
    const file = `air-${name}.bin`
    out.push({ name: `${name}-clear`, air: file, size: [3072, 768], spp: 16, uniforms: { ...none, ...CLEAR, uSeed: seed, ...light, ...extra } })
    out.push({ name: `${name}-cloudy`, air: file, size: [4096, 1024], spp: 24, uniforms: { ...none, ...PARTLY, uCover: cover, uSeed: seed, ...light, ...extra } })
  }
  // One closed grey ceiling; the viewer colours it for the time of day
  const a = air.noon
  out.push({ name: 'overcast', air: 'air-noon.bin', size: [3072, 768], spp: 24, uniforms: { ...none, uBase: 900, uTop: 2600, uDense: 0.018, uCover: 0.98, uSoft: 0.42, uFar: 34000, uKindMix: 1, uCirrus: 0, uSeed: 0.47, uSun: flip(a.dir), uSunLight: a.sun, uSkyLight: a.sky, uGroundLight: mul(a.sky, 0.6) } })
  return out
}
const norm = v => { const l = Math.hypot(...v); return v.map(x => x / l) }
