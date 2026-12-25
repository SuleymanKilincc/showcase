// Mixes the stored lights (scripts/stadium/looks.py) into the light of one moment. Light simply adds
// up, so each source is decoded, tinted, summed and stored again in the same form as before.
import * as THREE from 'three'
import { asset, loadLight, type LightValues, type StadiumModel } from './model'
import type { Look } from './moments'

export type MixedLight = LightValues // the same form, for the sum of all sources

const FULL = /* glsl */ `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`
const MOST = 3 // lights in one mix

// Per vertex and per seat, on the processor
export function mixValues(parts: { values: LightValues; tint: [number, number, number] }[], gamma: number): MixedLight {
  const decode = Float32Array.from({ length: 256 }, (_, i) => Math.pow(i / 255, gamma))
  // Finer steps in the dark, where the eye sees them
  const STEPS = 4096
  const encode = Uint8Array.from({ length: STEPS + 1 }, (_, i) => Math.round(255 * Math.pow((i / STEPS) ** 3, 1 / gamma)))
  const pack = (v: number) => encode[Math.round(STEPS * Math.cbrt(v > 1 ? 1 : v))]
  const verts: Record<string, Uint8Array> = {}
  for (const name of Object.keys(parts[0].values.verts)) {
    const n = parts[0].values.verts[name].length
    const out = new Uint8Array(n)
    const from = parts.map(p => p.values.verts[name])
    for (let i = 0; i < n; i++) {
      let v = 0
      for (let k = 0; k < parts.length; k++) v += decode[from[k][i]] * parts[k].tint[i % 3]
      out[i] = pack(v)
    }
    verts[name] = out
  }
  const count = parts[0].values.tint.length / 3
  const seats = new Uint8Array(count * 6)
  const tint = new Uint8Array(count * 3)
  const zone = new Float64Array(6)
  for (let s = 0; s < count; s++) {
    let [r, g, b] = [0, 0, 0]
    zone.fill(0)
    for (const { values, tint: c } of parts) {
      const o = s * 3
      const [tr, tg, tb] = [(values.tint[o] / 255) * c[0], (values.tint[o + 1] / 255) * c[1], (values.tint[o + 2] / 255) * c[2]]
      const k = tr + tg + tb
      let sum = 0
      for (let z = 0; z < 6; z++) {
        const v = decode[values.seats[s * 6 + z]]
        zone[z] += v * k
        sum += v
      }
      r += sum * tr
      g += sum * tg
      b += sum * tb
    }
    for (let z = 0; z < 6; z++) seats[s * 6 + z] = pack(zone[z])
    const all = r + g + b || 1
    tint[s * 3] = Math.round((r / all) * 255)
    tint[s * 3 + 1] = Math.round((g / all) * 255)
    tint[s * 3 + 2] = 255 - tint[s * 3] - tint[s * 3 + 1]
  }
  return { verts, seats, tint }
}

export class LightRoom {
  readonly map: THREE.WebGLRenderTarget // light atlas, encoded like the files
  readonly pitch: THREE.WebGLRenderTarget
  readonly env: THREE.WebGLRenderTarget // reflections, plain light values with blurred levels
  sky: THREE.WebGLRenderTarget | null = null
  private loader = new THREE.TextureLoader()
  private pictures = new Map<string, Promise<THREE.Texture>>()
  private quad: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>
  private scene = new THREE.Scene()
  private camera = new THREE.Camera()

  constructor(
    private renderer: THREE.WebGLRenderer,
    private model: StadiumModel,
    private low: boolean,
  ) {
    const stored = { depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter } as const
    this.map = new THREE.WebGLRenderTarget(low ? 2048 : 4096, 1280, stored)
    this.pitch = new THREE.WebGLRenderTarget(512, 345, stored)
    this.env = this.open(low ? 512 : 1024, low ? 256 : 512)
    const uniforms: Record<string, THREE.IUniform> = { uGamma: { value: model.gamma }, uIn: { value: 1 }, uOut: { value: 1 }, uEncode: { value: false } }
    for (let i = 0; i < MOST; i++) {
      uniforms[`t${i}`] = { value: null }
      uniforms[`c${i}`] = { value: new THREE.Vector3() }
    }
    this.quad = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({
        uniforms,
        vertexShader: FULL,
        fragmentShader: /* glsl */ `
          varying vec2 vUv;
          uniform float uGamma, uIn, uOut;
          uniform bool uEncode;
          ${Array.from({ length: MOST }, (_, i) => `uniform sampler2D t${i}; uniform vec3 c${i};`).join('\n')}
          float spread(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))) - 0.5; }
          void main() {
            vec3 sum = vec3(0.0);
            ${Array.from({ length: MOST }, (_, i) => `if (dot(c${i}, vec3(1.0)) > 0.0) sum += pow(texture2D(t${i}, vUv).rgb, vec3(uGamma)) * c${i};`).join('\n')}
            sum *= uIn;
            if (uEncode) sum = pow(clamp(sum / uOut, 0.0, 1.0), vec3(1.0 / uGamma)) + spread(gl_FragCoord.xy) / 255.0;
            gl_FragColor = vec4(sum, 1.0);
          }`,
        depthTest: false,
        depthWrite: false,
      }),
    )
    this.quad.frustumCulled = false
    this.scene.add(this.quad)
  }

  private open(w: number, h: number) {
    const has = (n: string) => this.renderer.extensions.has(n)
    const float = has('EXT_color_buffer_float') || has('EXT_color_buffer_half_float')
    return new THREE.WebGLRenderTarget(w, h, { type: float ? THREE.HalfFloatType : THREE.UnsignedByteType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, wrapS: THREE.RepeatWrapping, depthBuffer: false })
  }

  private picture(name: string) {
    let p = this.pictures.get(name)
    if (!p) {
      p = this.loader.loadAsync(asset(name)).then(t => {
        t.generateMipmaps = false
        t.minFilter = THREE.LinearFilter
        t.wrapS = THREE.RepeatWrapping
        return t
      })
      p.catch(() => this.pictures.delete(name))
      this.pictures.set(name, p)
    }
    return p
  }

  // Fetches what a moment needs. Nothing changes on screen until `use` is called.
  async load(look: Look) {
    const { low, model } = this
    const names = look.lights.map(l => l.name)
    const tail = low ? '-low.webp' : '.webp'
    const [atlas, pitch, env, sky, values] = await Promise.all([
      Promise.all(names.map(n => this.picture(`light/${n}${tail}`))),
      Promise.all(names.map(n => this.picture(`light/${n}-pitch.webp`))),
      Promise.all(names.map(n => this.picture(`light/${n}-env.webp`))),
      this.picture(`sky/${look.sky.name}${tail}`),
      Promise.all(names.map(n => loadLight(model, n))),
    ])
    const mixed = mixValues(look.lights.map((l, i) => ({ values: values[i], tint: l.tint })), model.gamma)
    const use = () => {
      const tints = look.lights.map(l => l.tint)
      this.draw(this.map, atlas, tints, model.lightMax, true)
      this.draw(this.pitch, pitch, tints, model.lightMax, true)
      this.draw(this.env, env, tints, model.envMax, false)
      const image = sky.image as HTMLImageElement
      if (this.sky?.width !== image.width) {
        this.sky?.dispose()
        this.sky = this.open(image.width, image.height)
      }
      this.draw(this.sky, [sky], [look.sky.tint], model.skies[look.sky.name], false)
      // The graphics card keeps only what the last mix needed
      const wanted = new Set([...atlas, ...pitch, ...env, sky])
      this.pictures.forEach(p => p.then(t => wanted.has(t) || t.dispose(), () => {}))
      return mixed
    }
    return use
  }

  private draw(target: THREE.WebGLRenderTarget, from: THREE.Texture[], tints: [number, number, number][], top: number, encode: boolean) {
    const u = this.quad.material.uniforms
    for (let i = 0; i < MOST; i++) {
      u[`t${i}`].value = from[i] ?? from[0]
      ;(u[`c${i}`].value as THREE.Vector3).set(...(tints[i] ?? [0, 0, 0]))
    }
    u.uIn.value = top
    u.uOut.value = top
    u.uEncode.value = encode
    const before = this.renderer.getRenderTarget()
    this.renderer.setRenderTarget(target)
    this.renderer.render(this.scene, this.camera)
    this.renderer.setRenderTarget(before)
  }

  dispose() {
    this.pictures.forEach(p => p.then(t => t.dispose(), () => {}))
    this.map.dispose()
    this.pitch.dispose()
    this.env.dispose()
    this.sky?.dispose()
    this.quad.geometry.dispose()
    this.quad.material.dispose()
  }
}
