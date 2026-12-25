// Puts the picture together from what the ray tracers bring, and keeps what they have found.
//
// A seat does not move. The light that arrives from a direction stays the same however the head is
// turned, so a finished traced picture is not thrown away when the view moves: it is kept with the
// direction it was taken in, and laid under every later view that looks the same way.
//
// The light of the LED screens is stored apart, as three amounts: from the left half of the ring,
// from its right half, and from the ribbon and boards. The colours they show right now are multiplied
// in at the very end, so the stands follow the show at once and without noise.
import * as THREE from 'three'
import { Pass } from 'postprocessing'
import type { Tracer } from './tracer'

const KEPT = 2
const each = (f: (i: number) => string) => Array.from({ length: KEPT }, (_, i) => f(i)).join('\n')

const FRAGMENT = /* glsl */ `
  uniform highp sampler2D tBase, tTrace, tLed, tOver, tMean;
  ${each(i => `uniform highp sampler2D tKept${i}, tGlow${i};`)}
  uniform mat4 uKeptView[${KEPT}];
  uniform vec2 uKept[${KEPT}]; // on or off, and how much finer or coarser than the view now
  uniform mat4 uUnproject;
  uniform vec3 uEye;
  uniform vec2 uSize;
  uniform float uCount, uRow, uFresh, uAgain;

  float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

  // What the screens add. The amounts have no colour of their own: the surface's comes from the light on it.
  vec3 screens(vec3 amount, vec3 on) {
    vec3 c = amount.r * texelFetch(tMean, ivec2(0), 0).rgb + amount.g * texelFetch(tMean, ivec2(1, 0), 0).rgb + amount.b * texelFetch(tMean, ivec2(2, 0), 0).rgb;
    return c * min(on / max(lum(on), 1e-4), vec3(6.0));
  }

  // A sharp resampling filter (Catmull-Rom in five taps), so that keeping costs no detail
  vec4 sharp(highp sampler2D t, vec2 uv) {
    vec2 size = vec2(textureSize(t, 0)), at = uv * size, c = floor(at - 0.5) + 0.5, f = at - c;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f), w12 = w1 + w2;
    vec2 p0 = (c - 1.0) / size, p3 = (c + 2.0) / size, p12 = (c + w2 / w12) / size;
    vec4 s = textureLod(t, vec2(p12.x, p0.y), 0.0) * w12.x * w0.y + textureLod(t, vec2(p0.x, p12.y), 0.0) * w0.x * w12.y
      + textureLod(t, p12, 0.0) * w12.x * w12.y + textureLod(t, vec2(p3.x, p12.y), 0.0) * w3.x * w12.y + textureLod(t, vec2(p12.x, p3.y), 0.0) * w12.x * w3.y;
    float w = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(s / w, 0.0);
  }

  void put(highp sampler2D light, highp sampler2D glow, mat4 view, vec2 info, vec3 d, inout float room, inout vec4 a, inout vec3 b) {
    if (info.x < 0.5 || room < 0.004) return;
    vec4 p = view * vec4(uEye + d * 10.0, 1.0);
    if (p.w <= 0.0) return;
    vec2 uv = p.xy / p.w * 0.5 + 0.5, in_ = 0.5 - abs(uv - 0.5);
    float edge = min(in_.x, in_.y);
    if (edge <= 0.001) return;
    vec4 g = textureLod(glow, uv, 0.0);
    // Too coarse once zoomed in, unsure near its rim
    float w = room * g.a * smoothstep(0.0, 0.035, edge) * (1.0 - smoothstep(1.4, 2.4, info.y));
    if (w < 0.004) return;
    a += sharp(light, uv) * w;
    b += g.rgb * w;
    room -= w;
  }

  // The mean of the samples so far. Neighbours that differ by no more than the samples themselves do
  // are averaged in; as those agree better and better, less and less is, until only the pixel is left.
  void calm(ivec2 px, float n, out vec4 t, out vec3 led) {
    ivec2 last = ivec2(uSize) - 1;
    t = texelFetch(tTrace, px, 0) / n;
    vec4 l = texelFetch(tLed, px, 0) / n;
    led = l.rgb;
    float here = lum(t.rgb) + lum(l.rgb), doubt = max(l.a - here * here, 0.0);
    for (int k = 0; k < 4; k++) {
      ivec2 q = clamp(px + ivec2(k & 1, k >> 1) * 2 - 1, ivec2(0), last);
      vec4 b = texelFetch(tLed, q, 0) / n;
      float s = lum(texelFetch(tTrace, q, 0).rgb) / n + lum(b.rgb);
      doubt += max(b.a - s * s, 0.0);
    }
    doubt = doubt / 5.0 / n;
    if (doubt < 1e-7 * (1.0 + here * here * 40.0)) return;
    vec4 mid = t;
    float w = 1.0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
      if (x == 0 && y == 0) continue;
      ivec2 q = px + ivec2(x, y);
      if (any(lessThan(q, ivec2(0))) || any(greaterThan(q, last))) continue;
      vec4 a = texelFetch(tTrace, q, 0) / n;
      vec3 b = texelFetch(tLed, q, 0).rgb / n;
      vec3 d = a.rgb - mid.rgb;
      float e = lum(a.rgb) + lum(b) - here, s = exp(-(e * e + dot(d, d) * 0.4) / (7.0 * doubt) - abs(a.a - mid.a) * 60.0 - float(x * x + y * y) * 0.12);
      t += a * s;
      led += b * s;
      w += s;
    }
    t /= w;
    led /= w;
  }

  // a: light and how much of the pixel it covers. b: the screens' share. Returns how sure this is.
  float gather(out vec4 a, out vec3 b) {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 far = uUnproject * vec4(gl_FragCoord.xy / uSize * 2.0 - 1.0, 1.0, 1.0);
    vec3 d = normalize(far.xyz / far.w - uEye);
    float room = 1.0;
    a = vec4(0.0);
    b = vec3(0.0);
    ${each(i => `put(tKept${i}, tGlow${i}, uKeptView[${i}], uKept[${i}], d, room, a, b);`)}
    float sure = 1.0 - room;
    // The picture that is being traced right now takes over as it settles
    float fresh = mix(uFresh, uAgain, sure);
    if (fresh > 0.0) {
      float n = max(uCount + (gl_FragCoord.y < uRow ? 1.0 : 0.0), 1.0);
      vec4 t, over = texelFetch(tOver, px, 0);
      vec3 led;
      calm(px, n, t, led);
      t.rgb = t.rgb * (1.0 - over.a) + over.rgb * t.a;
      a = a * (1.0 - fresh) + t * fresh;
      b = b * (1.0 - fresh) + led * (1.0 - over.a) * fresh;
      sure = sure * (1.0 - fresh) + fresh;
    }
    if (sure > 0.0) { a /= sure; b /= sure; }
    return sure;
  }

  #ifdef TAKE
    layout(location = 0) out highp vec4 oLight;
    layout(location = 1) out highp vec4 oGlow;
    void main() {
      vec4 a;
      vec3 b;
      float sure = gather(a, b);
      oLight = min(a, vec4(200.0));
      oGlow = vec4(min(b, vec3(50.0)), sure);
    }
  #else
    uniform highp sampler2D tTraced, tPlain, tDepth;
    uniform vec2 uClip, uSlope;
    uniform float uLive;
    layout(location = 0) out highp vec4 oColour;

    // The light of the small live picture over the detail of the plain one
    vec3 relight(vec3 base, ivec2 p) {
      float z = texelFetch(tDepth, p, 0).r;
      if (z >= 1.0) return base;
      vec2 size = vec2(textureSize(tPlain, 0)), uv = gl_FragCoord.xy / uSize;
      float here = uClip.x * uClip.y / (uClip.y - z * (uClip.y - uClip.x)) * length(vec3((uv * 2.0 - 1.0) * uSlope, 1.0));
      vec2 at = uv * size - 0.5, f = fract(at);
      ivec2 c = ivec2(floor(at));
      vec4 t = vec4(0.0);
      vec3 b = vec3(0.0);
      float w = 0.0;
      for (int k = 0; k < 4; k++) {
        ivec2 o = ivec2(k & 1, k >> 1), q = clamp(c + o, ivec2(0), ivec2(size) - 1);
        vec4 pb = texelFetch(tPlain, q, 0);
        if (pb.a < 0.0) continue;
        float s = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) + 0.02;
        s *= exp(-abs(pb.a - here) / (0.04 * here + 0.03)) + 1e-4;
        t += texelFetch(tTraced, q, 0) * s;
        b += pb.rgb * s;
        w += s;
      }
      if (w <= 0.0) return base;
      // A spot that has only just come into view shows the stored light until its paths agree
      float share = uLive * smoothstep(3.0, 26.0, t.a / w);
      return base * mix(vec3(1.0), clamp((t.rgb / w + 0.0015) / (b / w + 0.0015), 0.0, 3.0), share);
    }

    void main() {
      ivec2 px = ivec2(gl_FragCoord.xy);
      vec3 base = texelFetch(tBase, px, 0).rgb;
      vec4 a;
      vec3 b;
      float sure = gather(a, b);
      if (uLive > 0.0 && sure < 0.999) {
        vec3 lit = relight(base, px);
        if (sure <= 0.0) { oColour = vec4(lit, 1.0); return; }
        // Behind what is kept, screens and sky still come from the plain picture
        oColour = vec4(mix(lit, a.rgb + screens(b, a.rgb) + max(1.0 - a.a, 0.0) * base, sure), 1.0);
        return;
      }
      oColour = vec4(mix(base, a.rgb + screens(b, a.rgb) + max(1.0 - a.a, 0.0) * base, sure), 1.0);
    }
  #endif
`
const VERTEX = /* glsl */ `void main() { gl_Position = vec4(position.xy, 1.0, 1.0); }`

type Shot = { target: THREE.WebGLRenderTarget; view: THREE.Matrix4; angle: number }

const wide = (camera: THREE.PerspectiveCamera, height: number) => (2 * Math.tan((camera.fov * Math.PI) / 360)) / height

export class TracePass extends Pass {
  private uniforms: Record<string, THREE.IUniform>
  private show: THREE.ShaderMaterial
  private take: THREE.ShaderMaterial
  private shots: Shot[] = [] // the newest first
  private spare: Shot[] = []
  private now = { view: new THREE.Matrix4(), unproject: new THREE.Matrix4(), angle: 1 } // where the picture being traced looks

  constructor(mean: THREE.Texture) {
    super('TracePass')
    const none = null as THREE.Texture | null
    this.uniforms = {
      tBase: { value: none }, tTrace: { value: none }, tLed: { value: none }, tOver: { value: none }, tMean: { value: mean },
      uKeptView: { value: Array.from({ length: KEPT }, () => new THREE.Matrix4()) },
      uKept: { value: Array.from({ length: KEPT }, () => new THREE.Vector2()) },
      uUnproject: { value: new THREE.Matrix4() }, uEye: { value: new THREE.Vector3() }, uSize: { value: new THREE.Vector2(1, 1) },
      uCount: { value: 1 }, uRow: { value: 0 }, uFresh: { value: 0 }, uAgain: { value: 0 },
      tTraced: { value: none }, tPlain: { value: none }, tDepth: { value: none }, uLive: { value: 0 }, uClip: { value: new THREE.Vector2() }, uSlope: { value: new THREE.Vector2() },
    }
    for (let i = 0; i < KEPT; i++) Object.assign(this.uniforms, { [`tKept${i}`]: { value: none }, [`tGlow${i}`]: { value: none } })
    const make = (defines: Record<string, number>) =>
      new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: VERTEX, fragmentShader: FRAGMENT, defines, glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, toneMapped: false, blending: THREE.NoBlending })
    this.show = make({})
    this.take = make({ TAKE: 1 })
    this.fullscreenMaterial = this.show
    this.needsDepthTexture = true
    this.enabled = false
  }

  get holds() {
    return this.shots.length
  }

  setDepthTexture(t: THREE.Texture) {
    this.uniforms.tDepth.value = t
  }

  // The light changed or the viewer moved to another seat
  forget() {
    this.spare.push(...this.shots.splice(0))
  }

  // Call when the full picture starts over, before its first sample
  begin(camera: THREE.PerspectiveCamera, height: number) {
    this.now.view.copy(camera.projectionMatrix).multiply(camera.matrixWorldInverse)
    this.now.unproject.copy(camera.matrixWorld).multiply(camera.projectionMatrixInverse)
    this.now.angle = wide(camera, height)
  }

  // Keeps what is on show, before the tracer starts over for another view
  hold(renderer: THREE.WebGLRenderer, tracer: Tracer) {
    const { width, height } = tracer.target
    const shot = this.spare.pop() ?? {
      target: new THREE.WebGLRenderTarget(width, height, { count: 2, type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter }),
      view: new THREE.Matrix4(),
      angle: 1,
    }
    shot.target.setSize(width, height)
    shot.view.copy(this.now.view)
    shot.angle = this.now.angle
    this.aim(this.now.unproject, this.now.angle, width, height)
    const before = renderer.getRenderTarget()
    this.fullscreenMaterial = this.take
    renderer.setRenderTarget(shot.target)
    renderer.render(this.scene, this.camera)
    this.fullscreenMaterial = this.show
    renderer.setRenderTarget(before)
    this.shots.unshift(shot)
    this.spare.push(...this.shots.splice(KEPT))
  }

  private aim(unproject: THREE.Matrix4, angle: number, width: number, height: number) {
    const u = this.uniforms
    u.uUnproject.value.copy(unproject)
    u.uSize.value.set(width, height)
    for (let i = 0; i < KEPT; i++) {
      const shot = this.shots[i]
      u.uKept.value[i].set(shot ? 1 : 0, shot ? shot.angle / angle : 1)
      u[`tKept${i}`].value = shot ? shot.target.textures[0] : null
      u[`tGlow${i}`].value = shot ? shot.target.textures[1] : null
      if (shot) u.uKeptView.value[i].copy(shot.view)
    }
  }

  setLive(from: THREE.WebGLRenderTarget | null, share: number) {
    const u = this.uniforms
    u.uLive.value = from ? share : 0
    if (!from) return
    u.tTraced.value = from.textures[0]
    u.tPlain.value = from.textures[1]
  }

  // `fresh`: how far the running picture replaces the plain one; `again`: how far it replaces a kept one
  set(tracer: Tracer, over: THREE.Texture, fresh: number, again: number) {
    const u = this.uniforms
    u.tTrace.value = tracer.target.textures[0]
    u.tLed.value = tracer.target.textures[1]
    u.tOver.value = over
    u.uCount.value = tracer.samples
    u.uRow.value = tracer.doneRow
    u.uFresh.value = fresh
    u.uAgain.value = again
  }

  // Call every frame with the camera the picture is drawn with
  look(camera: THREE.PerspectiveCamera, width: number, height: number) {
    const u = this.uniforms
    const tall = Math.tan((camera.fov * Math.PI) / 360)
    u.uEye.value.copy(camera.position)
    u.uClip.value.set(camera.near, camera.far)
    u.uSlope.value.set(tall * camera.aspect, tall)
    this.aim(this.unproject.copy(camera.matrixWorld).multiply(camera.projectionMatrixInverse), wide(camera, height), width, height)
  }
  private unproject = new THREE.Matrix4()

  render(renderer: THREE.WebGLRenderer, input: THREE.WebGLRenderTarget, output: THREE.WebGLRenderTarget) {
    this.uniforms.tBase.value = input.texture
    renderer.setRenderTarget(this.renderToScreen ? null : output)
    renderer.render(this.scene, this.camera)
  }

  dispose() {
    for (const s of [...this.shots, ...this.spare]) s.target.dispose()
    this.shots = []
    this.spare = []
    this.show.dispose()
    this.take.dispose()
    super.dispose()
  }
}
