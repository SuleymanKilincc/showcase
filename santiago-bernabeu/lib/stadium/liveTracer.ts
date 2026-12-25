// Path tracing that never stops, for the Extreme setting. Each frame traces one path per pixel of a
// smaller picture. A seat does not move, so turning the head only turns the picture: earlier frames
// are turned along with it and keep piling up. What noise is left is smoothed along surfaces.
//
// Two pictures go through all of this side by side: what the paths brought, and what the plain
// renderer shows at the same spots. Their quotient holds only the light, without the fine detail,
// and is laid over the plain picture at full size.
import * as THREE from 'three'
import type { GpuTimer } from './gpuTimer'
import { TRACE_FRAGMENT, TRACE_VERTEX, type Tracer } from './tracer'

const SIZES = [0.25, 0.33, 0.42, 0.5, 0.6, 0.75]
const GOAL = 9 // milliseconds per frame for the paths

const HEAD = /* glsl */ `
  uniform highp sampler2D tTraced, tPlain, tFacing;
  uniform mat4 uUnproject;
  uniform vec3 uEye;
  uniform vec2 uTexel;
  vec3 rayOf(vec2 uv) { vec4 p = uUnproject * vec4(uv * 2.0 - 1.0, 1.0, 1.0); return normalize(p.xyz / p.w - uEye); }
`

const PILE = /* glsl */ `
  ${HEAD}
  uniform highp sampler2D tOldTraced, tOldPlain;
  uniform mat4 uBefore; // where the last frame saw each point
  uniform float uMost;
  uniform vec2 uOldTexel;
  layout(location = 0) out highp vec4 oTraced; // light, frames piled up
  layout(location = 1) out highp vec4 oPlain; // light, distance
  void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 t = texelFetch(tTraced, px, 0), b = texelFetch(tPlain, px, 0);
    vec3 d = rayOf(gl_FragCoord.xy * uTexel);
    vec4 p = uBefore * vec4(uEye + d * 10.0, 1.0);
    vec2 uv = p.xy / p.w * 0.5 + 0.5;
    vec4 oldT = vec4(0.0), oldB = vec4(0.0);
    float w = 0.0;
    if (p.w > 0.0 && all(lessThan(abs(uv - 0.5), vec2(0.5)))) {
      vec2 at = uv / uOldTexel - 0.5, f = fract(at);
      ivec2 base = ivec2(floor(at)), last = ivec2(1.0 / uOldTexel + 0.5) - 1;
      for (int k = 0; k < 4; k++) {
        ivec2 o = ivec2(k & 1, k >> 1), q = clamp(base + o, ivec2(0), last);
        vec4 hb = texelFetch(tOldPlain, q, 0);
        float s = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        // Only what was seen on the same thing
        s *= abs(hb.a - t.a) < 0.06 * abs(t.a) + 0.05 ? 1.0 : 0.0;
        oldT += texelFetch(tOldTraced, q, 0) * s;
        oldB += hb * s;
        w += s;
      }
    }
    float n = 0.0;
    if (w > 0.05) { oldT /= w; oldB /= w; n = min(oldT.a, uMost); }
    oTraced = vec4(mix(oldT.rgb, t.rgb, 1.0 / (n + 1.0)), n + 1.0);
    oPlain = vec4(mix(oldB.rgb, b.rgb, 1.0 / (n + 1.0)), t.a);
  }
`

const SMOOTH = /* glsl */ `
  ${HEAD}
  uniform int uStep;
  layout(location = 0) out highp vec4 oTraced;
  layout(location = 1) out highp vec4 oPlain;
  void main() {
    ivec2 px = ivec2(gl_FragCoord.xy), last = ivec2(1.0 / uTexel + 0.5) - 1;
    vec4 t = texelFetch(tTraced, px, 0), b = texelFetch(tPlain, px, 0);
    if (b.a < 0.0) { oTraced = t; oPlain = b; return; }
    vec3 n = texelFetch(tFacing, px, 0).xyz, here = rayOf(gl_FragCoord.xy * uTexel) * b.a;
    // The longer a spot has been watched, the less it borrows from its neighbours
    float share = clamp(9.0 / t.a, 0.03, 1.0), w = 1.0;
    vec3 sumT = t.rgb, sumB = b.rgb;
    float slack = 0.012 * b.a * (1.0 + 0.5 * float(uStep)) + 0.01;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
      if (x == 0 && y == 0) continue;
      ivec2 q = px + ivec2(x, y) * uStep;
      if (any(lessThan(q, ivec2(0))) || any(greaterThan(q, last))) continue;
      vec4 tb = texelFetch(tPlain, q, 0);
      if (tb.a < 0.0) continue;
      vec3 there = rayOf((vec2(q) + 0.5) * uTexel) * tb.a;
      float k = share * (x == 0 || y == 0 ? 0.6 : 0.36);
      k *= exp(-abs(dot(n, there - here)) / slack) * pow(max(dot(n, texelFetch(tFacing, q, 0).xyz), 0.0), 24.0);
      sumT += texelFetch(tTraced, q, 0).rgb * k;
      sumB += tb.rgb * k;
      w += k;
    }
    oTraced = vec4(sumT / w, t.a);
    oPlain = vec4(sumB / w, b.a);
  }
`

const pair = () => new THREE.WebGLRenderTarget(1, 1, { count: 2, type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter })

export class LiveTracer {
  frames = 0
  result: THREE.WebGLRenderTarget
  private raw = new THREE.WebGLRenderTarget(1, 1, { count: 3, type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter })
  private piles = [pair(), pair()]
  private work = [pair(), pair()]
  private paths: THREE.ShaderMaterial
  private pile: THREE.ShaderMaterial
  private smooth: THREE.ShaderMaterial
  private scene = new THREE.Scene()
  private camera = new THREE.Camera()
  private quad: THREE.Mesh
  private before = new THREE.Matrix4()
  private seed = 0
  private level = 1
  private cost = 0
  private timed = 0 // frames measured at this size
  private full = { w: 1, h: 1 }
  private compiled = false

  constructor(
    private renderer: THREE.WebGLRenderer,
    private tracer: Tracer,
    defines: Record<string, number | string>,
    private timer: GpuTimer,
  ) {
    this.result = this.piles[0]
    const own = { uUnproject: { value: new THREE.Matrix4() }, uEye: { value: new THREE.Vector3() } }
    const plain = { vertexShader: TRACE_VERTEX, glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false } as const
    this.paths = new THREE.ShaderMaterial({
      ...plain,
      fragmentShader: TRACE_FRAGMENT,
      defines: { ...defines, LIVE: 1 },
      uniforms: { ...tracer.uniforms, ...own, uSize: { value: new THREE.Vector2() }, uSample: { value: 0 }, uPixelAngle: { value: 0 }, uDepth: { value: 1 }, uCandidates: { value: 6 } },
    })
    const sources = () => ({ ...own, uTexel: { value: new THREE.Vector2() }, tTraced: { value: null }, tPlain: { value: null }, tFacing: { value: this.raw.textures[2] } })
    this.pile = new THREE.ShaderMaterial({ ...plain, fragmentShader: PILE, uniforms: { ...sources(), tOldTraced: { value: null }, tOldPlain: { value: null }, uBefore: { value: this.before }, uMost: { value: 120 }, uOldTexel: { value: new THREE.Vector2() } } })
    this.smooth = new THREE.ShaderMaterial({ ...plain, fragmentShader: SMOOTH, uniforms: { ...sources(), uStep: { value: 1 } } })
    this.quad = new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)), this.paths)
    this.quad.frustumCulled = false
    this.scene.add(this.quad)
    void this.compile()
  }

  private async compile() {
    for (const m of [this.paths, this.pile, this.smooth]) {
      this.quad.material = m
      await this.renderer.compileAsync(this.scene, this.camera).catch(() => {})
    }
    this.compiled = true
  }

  get ready() {
    return this.compiled && this.tracer.ready
  }

  setSize(w: number, h: number) {
    if (w === this.full.w && h === this.full.h) return
    this.full = { w, h }
    this.fit()
  }

  // The newest pile keeps its size: the next step reads it once more and carries it over
  private fit() {
    const w = Math.max(16, Math.round(this.full.w * SIZES[this.level]))
    const h = Math.max(16, Math.round(this.full.h * SIZES[this.level]))
    for (const t of [this.raw, ...this.work]) t.setSize(w, h)
    ;(this.paths.uniforms.uSize.value as THREE.Vector2).set(w, h)
    for (const m of [this.pile, this.smooth]) (m.uniforms.uTexel.value as THREE.Vector2).set(1 / w, 1 / h)
    this.cost = 0
    this.timed = 0
  }

  reset() {
    this.frames = 0
  }

  private draw(material: THREE.ShaderMaterial, target: THREE.WebGLRenderTarget) {
    this.quad.material = material
    this.renderer.setRenderTarget(target)
    this.renderer.render(this.scene, this.camera)
  }

  step(camera: THREE.PerspectiveCamera) {
    if (!this.ready) return
    if (this.timed > 24) {
      const next = this.cost > GOAL * 1.3 ? this.level - 1 : this.cost < GOAL * 0.5 ? this.level + 1 : this.level
      if (next !== this.level && SIZES[next]) {
        this.level = next
        this.fit()
      }
    }
    const { renderer, raw, piles, work } = this
    const auto = renderer.autoClear
    const target = renderer.getRenderTarget()
    renderer.autoClear = false
    const u = this.paths.uniforms
    u.uUnproject.value.copy(camera.matrixWorld).multiply(camera.projectionMatrixInverse)
    u.uEye.value.copy(camera.position)
    u.uSample.value = this.seed = (this.seed + 1) % 4096
    u.uPixelAngle.value = (2 * Math.tan((camera.fov * Math.PI) / 360)) / raw.height
    this.timer.begin()
    this.draw(this.paths, raw)
    // The first few are slow while the card wakes up
    this.timer.end(ms => {
      if (this.timed++ > 6) this.cost = this.cost ? this.cost * 0.85 + ms * 0.15 : ms
    })

    const old = piles[0]
    const now = piles[1]
    now.setSize(raw.width, raw.height)
    const p = this.pile.uniforms
    p.uOldTexel.value.set(1 / old.width, 1 / old.height)
    p.tTraced.value = raw.textures[0]
    p.tPlain.value = raw.textures[1]
    p.tOldTraced.value = old.textures[0]
    p.tOldPlain.value = old.textures[1]
    p.uMost.value = this.frames ? 72 : 0
    this.draw(this.pile, now)
    piles.reverse()
    this.before.copy(camera.projectionMatrix).multiply(camera.matrixWorldInverse)

    let from = now
    ;[1, 2, 4, 8].forEach((step, i) => {
      const s = this.smooth.uniforms
      s.tTraced.value = from.textures[0]
      s.tPlain.value = from.textures[1]
      s.uStep.value = step
      this.draw(this.smooth, work[i % 2])
      from = work[i % 2]
    })
    this.result = from
    this.frames++
    renderer.setRenderTarget(target)
    renderer.autoClear = auto
  }

  get size() {
    return { width: this.raw.width, height: this.raw.height, cost: this.cost }
  }

  dispose() {
    for (const t of [this.raw, ...this.piles, ...this.work]) t.dispose()
    for (const m of [this.paths, this.pile, this.smooth]) m.dispose()
    this.quad.geometry.dispose()
  }
}
