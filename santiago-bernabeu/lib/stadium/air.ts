// What hangs in the air: haze with light shafts through it, and rain.
import * as THREE from 'three'
import { Pass } from 'postprocessing'
import type { StadiumModel } from './model'

type Uniforms = Record<string, THREE.IUniform>

const FULL = /* glsl */ `varying vec2 vUv; void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 1.0, 1.0); }`

// How much light the big lamps send through each point of the bowl, on a coarse grid. Lamps never
// move, so this is worked out once.
const BOX = { min: [-128, -2, -108], size: [256, 60, 216], cells: [64, 20, 54] }

export function lampField(lights: StadiumModel['lights']) {
  const [nx, ny, nz] = BOX.cells
  const data = new Uint16Array(nx * ny * nz * 4)
  const big = lights.filter(l => l[6] > 700)
  let o = 0
  for (let z = 0; z < nz; z++)
    for (let y = 0; y < ny; y++)
      for (let x = 0; x < nx; x++, o += 4) {
        // A 3D texture runs x first, then y, then z
        const p = [x, y, z].map((v, k) => BOX.min[k] + ((v + 0.5) / BOX.cells[k]) * BOX.size[k])
        let [r, g, b] = [0, 0, 0]
        for (const l of big) {
          // Blender's axes to three.js's
          const d = [p[0] - l[0], p[1] - l[2], p[2] + l[1]]
          const far = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
          const along = (d[0] * l[3] + d[1] * l[5] - d[2] * l[4]) / Math.sqrt(far + 1e-6)
          const edge = Math.cos(l[7] / 2)
          const k = Math.min(1, Math.max(0, (along - edge) / (1 - edge)))
          const e = ((l[6] / (4 * Math.PI) / Math.PI) * k * k * (3 - 2 * k)) / (far + 3)
          r += e * l[9]
          g += e * l[10]
          b += e * l[11]
        }
        data.set([r, g, b, 1].map(v => THREE.DataUtils.toHalfFloat(v)), (z * ny * nx + y * nx + x) * 4)
      }
  const t = new THREE.Data3DTexture(data, nx, ny, nz)
  t.format = THREE.RGBAFormat
  t.type = THREE.HalfFloatType
  t.minFilter = t.magFilter = THREE.LinearFilter
  t.needsUpdate = true
  return t
}

const VIEW = /* glsl */ `
  uniform highp sampler2D tDepth;
  uniform mat4 uUnproject;
  uniform vec3 uEye;
  uniform vec2 uClip;
  uniform vec3 uForward;
  float metresAt(vec2 uv) {
    float z = texture2D(tDepth, uv).r;
    return z >= 1.0 ? -1.0 : uClip.x * uClip.y / (uClip.y - z * (uClip.y - uClip.x));
  }
  vec3 rayAt(vec2 uv) { vec4 p = uUnproject * vec4(uv * 2.0 - 1.0, 1.0, 1.0); return normalize(p.xyz / p.w - uEye); }
`

export class AirPass extends Pass {
  private half: THREE.WebGLRenderTarget
  private march: THREE.ShaderMaterial
  private blend: THREE.ShaderMaterial
  private field: THREE.Data3DTexture

  constructor(
    private view: THREE.PerspectiveCamera,
    lights: StadiumModel['lights'],
    shared: Uniforms,
    steps: number,
  ) {
    super('AirPass')
    this.needsDepthTexture = true
    this.field = lampField(lights)
    this.half = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter })
    const place = { tDepth: { value: null }, uUnproject: { value: new THREE.Matrix4() }, uEye: { value: new THREE.Vector3() }, uForward: { value: new THREE.Vector3() }, uClip: { value: new THREE.Vector2() } }
    this.march = new THREE.ShaderMaterial({
      vertexShader: FULL,
      uniforms: { ...shared, ...place, uField: { value: this.field }, uTurn: { value: 0 } },
      defines: { STEPS: steps, SUN_TAPS: 1 },
      fragmentShader: /* glsl */ `
        #define PI 3.14159265359
        precision highp sampler3D;
        varying vec2 vUv;
        uniform vec4 uHaze;
        uniform float uAir, uLamps, uTurn, uLightMax;
        uniform sampler3D uField;
        ${VIEW}
        // Only the shadow lookup is needed from the surface code
        uniform highp sampler2D uShadow;
        uniform mat4 uShadowView;
        uniform vec3 uSunDir, uSunLight;
        float sunHard(vec3 p) {
          vec3 q = (uShadowView * vec4(p, 1.0)).xyz;
          return all(lessThan(abs(q.xy - 0.5), vec2(0.5))) ? step(q.z, textureLod(uShadow, q.xy, 0.0).r) : 1.0;
        }
        void main() {
          vec3 d = rayAt(vUv);
          float far = metresAt(vUv), lean = max(dot(d, uForward), 0.2);
          far = far < 0.0 ? clamp(120.0 / max(d.y + 0.15, 0.15), 60.0, 400.0) : min(far / lean, 420.0);
          // Seen from above there is hardly any air in between
          float thin = 1.0 - 0.8 * smoothstep(40.0, 80.0, uEye.y);
          float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))) + uTurn);
          float mu = dot(d, uSunDir), g = 0.62;
          float phase = mix((1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * mu, 1.5)), 1.0 / (4.0 * PI), 0.45);
          float dt = far / float(STEPS), T = 1.0;
          vec3 sum = vec3(0.0);
          bool sunny = uSunLight.r > 0.0;
          for (int k = 0; k < STEPS; k++) {
            vec3 p = uEye + d * (float(k) + jitter) * dt;
            float low = exp(-max(p.y, 0.0) / 60.0);
            float out_ = uHaze.a * thin * low, dust = uAir * thin * low;
            vec3 light = uHaze.rgb * out_;
            vec3 q = (p - vec3(${BOX.min.map(v => v.toFixed(1)).join(', ')})) / vec3(${BOX.size.map(v => v.toFixed(1)).join(', ')});
            if (all(lessThan(abs(q - 0.5), vec3(0.5)))) light += texture(uField, q).rgb * uLamps * dust * 0.25;
            if (sunny) light += uSunLight * PI * phase * dust * sunHard(p);
            float keep = exp(-out_ * dt);
            sum += T * light * dt * (0.5 + 0.5 * keep);
            T *= keep;
          }
          gl_FragColor = vec4(sum, T);
        }`,
      depthTest: false,
      depthWrite: false,
    })
    this.blend = new THREE.ShaderMaterial({
      vertexShader: FULL,
      uniforms: { ...place, tBase: { value: null }, tAir: { value: this.half.texture }, uTexel: { value: new THREE.Vector2() } },
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        uniform sampler2D tBase, tAir;
        uniform vec2 uTexel;
        ${VIEW}
        void main() {
          // Average sixteen neighbours at the same distance: that is one full round of the jitter
          float here = metresAt(vUv);
          vec4 sum = vec4(0.0);
          float w = 0.0;
          for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
            vec2 at = vUv + (vec2(x, y) - 1.5) * uTexel;
            float there = metresAt(at);
            float k = here < 0.0 || there < 0.0 ? float(here < 0.0 && there < 0.0) : exp(-abs(there - here) / (0.08 * here + 0.2));
            k += 1e-4;
            sum += texture2D(tAir, at) * k;
            w += k;
          }
          sum /= w;
          gl_FragColor = vec4(texture2D(tBase, vUv).rgb * sum.a + sum.rgb, 1.0);
        }`,
      depthTest: false,
      depthWrite: false,
    })
  }

  setDepthTexture(t: THREE.Texture) {
    this.march.uniforms.tDepth.value = t
    this.blend.uniforms.tDepth.value = t
  }

  setSize(w: number, h: number) {
    this.half.setSize(Math.max(1, w >> 1), Math.max(1, h >> 1))
    this.blend.uniforms.uTexel.value.set(1 / this.half.width, 1 / this.half.height)
  }

  render(renderer: THREE.WebGLRenderer, input: THREE.WebGLRenderTarget, output: THREE.WebGLRenderTarget) {
    const c = this.view
    const u = this.march.uniforms
    u.uUnproject.value.copy(c.matrixWorld).multiply(c.projectionMatrixInverse)
    u.uEye.value.copy(c.position)
    c.getWorldDirection(u.uForward.value)
    u.uClip.value.set(c.near, c.far)
    this.fullscreenMaterial = this.march
    renderer.setRenderTarget(this.half)
    renderer.render(this.scene, this.camera)
    this.blend.uniforms.tBase.value = input.texture
    this.fullscreenMaterial = this.blend
    renderer.setRenderTarget(this.renderToScreen ? null : output)
    renderer.render(this.scene, this.camera)
  }

  dispose() {
    this.half.dispose()
    this.march.dispose()
    this.blend.dispose()
    this.field.dispose()
    super.dispose()
  }
}

// Falling streaks above the pitch, placed and moved on the graphics card
export class Rain {
  readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>

  constructor(count: number, shared: Uniforms, tested: boolean, tone: string) {
    const g = new THREE.InstancedBufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 1, 1, 0, -1, 1, 0], 3))
    g.setIndex([0, 1, 2, 0, 2, 3])
    const seeds = new Float32Array(count * 4)
    let s = 7
    for (let i = 0; i < seeds.length; i++) seeds[i] = (s = (s * 16807) % 2147483647) / 2147483647
    g.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seeds, 4))
    g.instanceCount = count
    this.mesh = new THREE.Mesh(
      g,
      new THREE.ShaderMaterial({
        uniforms: { ...shared, uSize: { value: new THREE.Vector2(1, 1) }, uPixel: { value: 0.001 }, tDepth: { value: null }, uClip: { value: new THREE.Vector2() } },
        defines: { ...(tested ? { DEPTH: 1 } : { TO_SCREEN: 1 }) },
        vertexShader: /* glsl */ `
          attribute vec4 aSeed;
          uniform float uTime, uPixel, uCut;
          varying float vAlpha, vFar;
          varying vec2 vAt;
          void main() {
            const vec3 lo = vec3(-56.5, 0.0, -37.5), size = vec3(113.0, 53.0, 75.0);
            float speed = 7.5 + 2.5 * aSeed.w;
            vec3 fall = normalize(vec3(0.05 + 0.03 * sin(uTime * 0.4), -1.0, 0.03));
            vec3 p = lo + fract(aSeed.xyz + vec3(0.0, -uTime * speed / size.y, 0.0)) * size;
            // Round corners, as the opening has
            vec2 q = abs(p.xz) - (vec2(56.9, 37.9) - 8.4);
            bool inside = length(max(q, 0.0)) < 8.4 && p.y < uCut + 8.0;
            vec3 to = p - cameraPosition;
            float far = length(to), wide = 0.006 + 0.004 * aSeed.w, seen = max(wide, far * uPixel * 0.75);
            vec3 side = normalize(cross(fall, to));
            p += side * position.x * seen - fall * position.y * speed * 0.045;
            vAlpha = inside ? min(1.0, wide / seen * 4.0) * smoothstep(0.4, 1.6, far) : 0.0;
            vAt = position.xy;
            gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
            vFar = gl_Position.w;
            if (!inside) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
          }`,
        fragmentShader: /* glsl */ `
          ${tone}
          uniform vec3 uRainLight;
          uniform float uRain, uExposure;
          uniform highp sampler2D tDepth;
          uniform vec2 uSize, uClip;
          varying float vAlpha, vFar;
          varying vec2 vAt;
          void main() {
            #ifdef DEPTH
              float z = texture2D(tDepth, gl_FragCoord.xy / uSize).r;
              if (z < 1.0 && uClip.x * uClip.y / (uClip.y - z * (uClip.y - uClip.x)) < vFar) discard;
            #endif
            float a = vAlpha * uRain * (1.0 - vAt.x * vAt.x) * smoothstep(0.0, 0.25, vAt.y) * smoothstep(1.0, 0.6, vAt.y);
            vec3 c = uRainLight;
            #ifdef TO_SCREEN
              c = toDisplay(c * uExposure);
            #endif
            gl_FragColor = vec4(c, a * 0.75);
          }`,
        transparent: true,
        depthWrite: false,
        depthTest: !tested,
        side: THREE.DoubleSide,
      }),
    )
    this.mesh.frustumCulled = false
    this.mesh.renderOrder = 20
  }

  aim(camera: THREE.PerspectiveCamera, w: number, h: number) {
    const u = this.mesh.material.uniforms
    u.uPixel.value = (2 * Math.tan((camera.fov * Math.PI) / 360)) / h
    u.uSize.value.set(w, h)
    u.uClip.value.set(camera.near, camera.far)
  }

  dispose() {
    this.mesh.geometry.dispose()
    this.mesh.material.dispose()
  }
}

export class RainPass extends Pass {
  constructor(
    private rain: Rain,
    private view: THREE.PerspectiveCamera,
  ) {
    super('RainPass')
    this.needsSwap = false
    this.needsDepthTexture = true
    this.scene = new THREE.Scene()
    this.scene.add(rain.mesh)
  }
  setDepthTexture(t: THREE.Texture) {
    this.rain.mesh.material.uniforms.tDepth.value = t
  }
  render(renderer: THREE.WebGLRenderer, input: THREE.WebGLRenderTarget) {
    this.rain.aim(this.view, input.width, input.height)
    const auto = renderer.autoClear
    renderer.autoClear = false
    renderer.setRenderTarget(input)
    renderer.render(this.scene, this.view)
    renderer.autoClear = auto
  }
}
