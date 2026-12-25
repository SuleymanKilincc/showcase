// What runs on the LED screens: a loop of motion graphics, a match clock, live pictures from cameras
// inside the stadium, and the advertising boards. It is drawn on the graphics card into two
// textures, which the screens then show like any other picture.
import * as THREE from 'three'
import { BOARD_TALL, BOARD_TILE, SCREEN_TALL, SCREEN_TILE, SIDE_TALL, TONE } from './shaders'

export type ShowText = { venue: string; seat: string[]; words: { welcome: string; live: string; home: string; away: string; noise: string; yours: string; seats: string }; ads: string[] }

const TALL = SIDE_TALL + SCREEN_TALL
const MID = SCREEN_TILE / 2
const PIXELS = 160 // height of the letters as drawn on their canvases

type Rgb = [number, number, number]
const WHITE: Rgb = [1, 1, 1]
const GOLD: Rgb = [1, 0.8, 0.42]
const ICE: Rgb = [0.55, 0.82, 1]

type Quad = { x: number; y: number; w: number; h: number; map?: THREE.Texture | null; colour?: Rgb; alpha?: number; from?: number; to?: number; shine?: number; feed?: boolean; edge?: number }

const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v))
const out = (t: number) => 1 - Math.pow(1 - clamp(t), 3)
const inOut = (t: number) => {
  const c = clamp(t)
  return c * c * (3 - 2 * c)
}
// Up at the start of a scene and down again at its end
const hold = (t: number, length: number, fade = 0.5) => out(t / fade) * (1 - inOut((t - length + fade) / fade))

const FLAT_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
`

const QUAD_FRAGMENT = /* glsl */ `
  ${TONE}
  varying vec2 vUv;
  uniform sampler2D uMap;
  uniform vec3 uColour;
  uniform float uAlpha, uFrom, uTo, uShine, uEdge;
  uniform int uMode; // 0 plain, 1 letters, 2 live picture
  void main() {
    float a = uAlpha * smoothstep(uFrom - 0.02, uFrom + 0.02, vUv.x) * (1.0 - smoothstep(uTo - 0.02, uTo + 0.02, vUv.x));
    vec3 c = uColour;
    if (uMode == 1) a *= texture2D(uMap, vUv).r;
    if (uMode == 2) c = toDisplay(texture2D(uMap, vUv).rgb * uColour);
    // A band of light that runs over the letters
    c += uShine * exp(-pow((vUv.x + vUv.y * 0.12 - uEdge) * 9.0, 2.0));
    gl_FragColor = vec4(c, a);
  }
`

const BACK_FRAGMENT = /* glsl */ `
  varying vec2 vUv;
  uniform float uT, uWipe, uBeat;
  uniform int uNow, uNext;
  uniform bool uBoard;
  float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
  float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
  const float T = ${SCREEN_TILE.toFixed(4)};
  const float TAU = 6.2831853;

  // Folded silk, lit from the side
  vec3 silk(vec2 p, vec3 deep, vec3 body, vec3 light) {
    float w = p.x / T * TAU, y = p.y;
    float a = sin(w + uT * 0.33 + y * 0.32) + 0.6 * sin(w * 2.0 - uT * 0.46 + y * 0.55 + 1.7);
    float b = sin(w * 3.0 + uT * 0.26 - y * 0.42 + a * 0.9), c = sin(w * 5.0 - uT * 0.38 + y * 0.30 + b * 1.3);
    float slope = cos(w * 3.0 + uT * 0.26 - y * 0.42 + a * 0.9);
    vec3 col = mix(deep, body, 0.5 + 0.35 * a);
    col += light * pow(0.5 + 0.5 * b, 4.0) * (0.55 + 0.45 * slope) * 0.75;
    col += light * pow(0.5 + 0.5 * c, 14.0) * 0.45;
    return col;
  }
  // Slanted bars racing past
  vec3 race(vec2 p) {
    vec3 col = mix(vec3(0.02, 0.05, 0.20), vec3(0.04, 0.16, 0.55), 0.5 + 0.5 * sin(p.x / T * TAU - uT * 0.5));
    for (int k = 0; k < 4; k++) {
      float f = float(k), size = T / (6.0 + f * 5.0), x = p.x + p.y * 0.55 + uT * (5.0 + 4.0 * f);
      float id = mod(floor(x / size), 6.0 + f * 5.0), u = fract(x / size), on = step(0.62, hash(vec2(id, f + 3.0)));
      col += on * smoothstep(0.0, 0.02, u) * smoothstep(0.42, 0.40, u) * mix(vec3(0.10, 0.45, 1.0), vec3(0.95), hash(vec2(id, f + 9.0)) * 0.6) * (0.55 - f * 0.11);
    }
    return col;
  }
  // Drifting lights out of focus, warm on dark
  vec3 embers(vec2 p) {
    vec3 col = mix(vec3(0.035, 0.022, 0.05), vec3(0.16, 0.085, 0.03), clamp(p.y / 11.0, 0.0, 1.0));
    for (int k = 0; k < 3; k++) {
      float f = float(k), n = 22.0 - f * 6.0, size = T / n;
      vec2 q = vec2(p.x + uT * (0.35 + f * 0.25), p.y + uT * (0.5 + f * 0.3)) / size, i = floor(q);
      i.x = mod(i.x, n);
      vec2 r = vec2(hash(i + f * 17.0), hash(i.yx + f * 31.0));
      float d = length(fract(q) - 0.25 - 0.5 * r), s = 0.07 + 0.13 * hash(i + 5.0);
      col += vec3(1.0, 0.66, 0.26) * smoothstep(s, s * 0.72, d) * (0.10 + 0.40 * pow(0.5 + 0.5 * sin(uT * (0.7 + r.x) + r.y * TAU), 2.0));
    }
    return col;
  }
  // A sound meter that jumps with the beat
  vec3 meter(vec2 p) {
    float n = 124.0, i = floor(p.x / T * n), u = fract(p.x / T * n), tall = p.y > ${SIDE_TALL.toFixed(1)} ? ${SCREEN_TALL.toFixed(1)} : ${SIDE_TALL.toFixed(1)};
    float y = p.y > ${SIDE_TALL.toFixed(1)} ? p.y - ${SIDE_TALL.toFixed(1)} : p.y, up = 1.0 - y / tall;
    float swing = noise(vec2(i * 0.31, uT * 3.0)) * 0.55 + noise(vec2(i * 0.9, uT * 7.0)) * 0.45;
    float level = 0.10 + 0.85 * swing * (0.45 + 0.55 * uBeat);
    float cell = fract(up * tall / 0.42), lit = step(floor(up * tall / 0.42) * 0.42 / tall, level) * step(0.16, u) * step(0.2, cell);
    vec3 hot = mix(vec3(0.05, 0.35, 1.0), mix(vec3(0.55, 0.25, 1.0), vec3(1.0, 0.25, 0.35), smoothstep(0.55, 0.9, up)), smoothstep(0.2, 0.6, up));
    return vec3(0.012, 0.016, 0.05) + hot * lit * 0.85 + vec3(0.05, 0.08, 0.28) * uBeat * (1.0 - up);
  }
  // A slow studio backdrop for scores and live pictures
  vec3 studio(vec2 p) {
    float g = 0.5 + 0.5 * sin(p.x / T * TAU + uT * 0.2), y = p.y > ${SIDE_TALL.toFixed(1)} ? (p.y - ${SIDE_TALL.toFixed(1)}) / ${SCREEN_TALL.toFixed(1)} : p.y / ${SIDE_TALL.toFixed(1)};
    vec3 col = mix(vec3(0.012, 0.022, 0.075), vec3(0.03, 0.085, 0.30), g * (1.0 - y));
    float s = (p.x + p.y * 0.55) / (T / 48.0);
    col += vec3(0.04, 0.09, 0.26) * step(0.5, fract(s + uT * 0.16)) * (1.0 - y) * 0.6;
    col += vec3(0.15, 0.45, 1.0) * (smoothstep(0.03, 0.0, y) + smoothstep(0.97, 1.0, y)) * 0.8;
    return col;
  }
  vec3 style(int k, vec2 p) {
    if (k == 0) return silk(p, vec3(0.012, 0.030, 0.17), vec3(0.055, 0.15, 0.62), vec3(0.45, 0.62, 1.0));
    if (k == 1) return race(p);
    if (k == 2) return embers(p);
    if (k == 3) return meter(p);
    if (k == 4) return studio(p);
    return silk(p, vec3(0.01, 0.07, 0.09), vec3(0.02, 0.24, 0.28), vec3(0.25, 0.70, 0.66));
  }
  // One advert fills a whole length of board
  vec3 advert(int k) {
    float x = vUv.x;
    if (k == 0) return mix(vec3(0.02, 0.05, 0.34), vec3(0.06, 0.20, 0.80), 0.5 + 0.5 * sin(x * TAU * 2.0 + uT * 1.4));
    if (k == 1) return vec3(0.80, 0.83, 0.90) - 0.10 * step(0.5, fract(x * 24.0 + vUv.y * 0.35 + uT * 0.5));
    if (k == 2) return mix(vec3(0.0, 0.16, 0.20), vec3(0.0, 0.42, 0.46), 0.5 + 0.5 * sin(x * TAU * 3.0 - uT * 1.8));
    return mix(vec3(0.12, 0.02, 0.24), vec3(0.42, 0.06, 0.50), 0.5 + 0.5 * sin(x * TAU * 2.0 - uT * 1.1));
  }
  void main() {
    vec2 p = vec2(vUv.x * T, (1.0 - vUv.y) * ${TALL.toFixed(1)});
    if (uBoard) {
      // Boards change like a roller blind
      gl_FragColor = vec4(vUv.y > uWipe ? advert(uNow) : advert(uNext), 1.0);
      return;
    }
    float s = uWipe * 1.3 - 0.15 - (fract(vUv.x * 4.0 + p.y * 0.012));
    vec3 col = s > 0.0 ? style(uNext, p) : style(uNow, p);
    col += vec3(0.8, 0.9, 1.0) * exp(-abs(s) * 60.0) * step(0.001, uWipe) * step(uWipe, 0.999);
    gl_FragColor = vec4(col, 1.0);
  }
`

type Letters = { texture: THREE.CanvasTexture; ratio: number }

export class Show {
  readonly screen: THREE.WebGLRenderTarget
  readonly boards: THREE.WebGLRenderTarget
  // The average colour of the ring's left half, its right half, and the ribbon and boards
  readonly mean = new THREE.WebGLRenderTarget(3, 1, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter })
  private average: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>
  power = 1 // how bright the screens run
  feed: THREE.Texture | null = null // the live camera picture
  private camera = new THREE.OrthographicCamera(0, SCREEN_TILE, 0, TALL, -1, 1)
  private boardCamera = new THREE.OrthographicCamera(0, BOARD_TILE, 0, BOARD_TALL, -1, 1)
  private back: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>
  private scene = new THREE.Scene()
  private pool: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>[] = []
  private used = 0
  private plane = new THREE.PlaneGeometry(1, 1)
  private letters = new Map<string, Letters>()
  private text: ShowText | null = null
  private started = 0
  private kickoff = 0
  private last = -1

  constructor(
    private font: string,
    width: number,
    anisotropy: number,
  ) {
    const make = (w: number, h: number) => {
      const t = new THREE.WebGLRenderTarget(w, h, { depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, wrapS: THREE.RepeatWrapping })
      t.texture.anisotropy = anisotropy
      return t
    }
    this.screen = make(width, Math.round((width * TALL) / SCREEN_TILE))
    this.boards = make(width, Math.round((width * BOARD_TALL) / BOARD_TILE))
    this.back = new THREE.Mesh(
      this.plane,
      new THREE.ShaderMaterial({
        vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy * 2.0, 0.0, 1.0); }',
        fragmentShader: BACK_FRAGMENT,
        uniforms: { uT: { value: 0 }, uWipe: { value: 0 }, uBeat: { value: 0 }, uNow: { value: 0 }, uNext: { value: 0 }, uBoard: { value: false } },
        depthTest: false,
        depthWrite: false,
      }),
    )
    this.back.frustumCulled = false
    this.back.renderOrder = -1
    this.scene.add(this.back)
    // The factors are the brightness that screenColour and boardColour in shaders.ts give the same pictures
    this.average = new THREE.Mesh(
      new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3)),
      new THREE.ShaderMaterial({
        vertexShader: 'void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader: /* glsl */ `
          uniform sampler2D tScreen, tBoards;
          uniform float uLed;
          // A real screen is far brighter than a picture of it can show; what it lights is not
          #define CAST 8.0
          void main() {
            int part = int(gl_FragCoord.x);
            vec3 sum = vec3(0.0);
            for (int y = 0; y < 4; y++) for (int x = 0; x < 12; x++) {
              vec2 at = (vec2(x, y) + 0.5) / vec2(12.0, 4.0);
              vec3 c = part == 2 ? textureLod(tBoards, at, 5.0).rgb : textureLod(tScreen, vec2((at.x + float(part)) * 0.5, at.y), 5.0).rgb;
              sum += pow(c, vec3(2.2));
            }
            gl_FragColor = vec4(sum / 48.0 * (part == 2 ? 2.1 : 2.7) * CAST * uLed, 1.0);
          }`,
        uniforms: { tScreen: { value: this.screen.texture }, tBoards: { value: this.boards.texture }, uLed: { value: 1 } },
        depthTest: false,
        depthWrite: false,
      }),
    )
    this.average.frustumCulled = false
  }

  setText(text: ShowText, now: number) {
    const seat = text.seat.join()
    // A newly taken seat goes on the big screens at once
    if (this.text && seat && seat !== this.text.seat.join()) this.started = now - this.startOf('seat')
    this.text = text
    this.last = -1
  }

  private readonly scenesInOrder = [
    { name: 'welcome', length: 10, style: 0 },
    { name: 'live', length: 16, style: 4 },
    { name: 'noise', length: 8, style: 3 },
    { name: 'score', length: 12, style: 1 },
    { name: 'seat', length: 10, style: 2 },
    { name: 'live', length: 16, style: 4 },
    { name: 'ad', length: 8, style: 5 },
  ] as const
  // Without a camera picture the score takes its place
  private get plan() {
    return this.feed ? this.scenesInOrder : this.scenesInOrder.filter(s => s.name !== 'live')
  }
  private startOf(name: string) {
    let t = 0
    for (const s of this.plan) {
      if (s.name === name) return t
      t += s.length
    }
    return 0
  }

  // Which camera is on air, and for how long already
  get shot() {
    const on = this.where(this.clock).find(s => s.name === 'live')
    const at = Math.max(0, on?.at ?? 0)
    const length = 16 / 3
    const round = Math.floor(this.clock / this.plan.reduce((n, s) => n + s.length, 0)) * 6 + (this.clock % 80 > 40 ? 3 : 0)
    return { index: round + Math.floor(at / length), at: at % length, length }
  }

  get live() {
    return this.where(this.clock).some(s => s.name === 'live')
  }
  private clock = 0
  private exposure = 1

  // The scene that is on, and the next one while they change over
  private where(t: number) {
    const total = this.plan.reduce((n, s) => n + s.length, 0)
    let at = ((t % total) + total) % total
    let i = 0
    while (at >= this.plan[i].length) at -= this.plan[i++].length
    const now = { ...this.plan[i], at }
    const after = this.plan[(i + 1) % this.plan.length]
    return at > now.length - 0.7 ? [now, { ...after, at: at - now.length }] : [now]
  }

  private write(s: string): Letters {
    let l = this.letters.get(s)
    if (l) return l
    const canvas = document.createElement('canvas')
    const c = canvas.getContext('2d')!
    const font = `800 ${PIXELS}px ${this.font}`
    c.font = font
    canvas.width = Math.min(4096, Math.ceil(c.measureText(s).width + PIXELS * 0.2))
    canvas.height = Math.ceil(PIXELS * 1.28)
    c.font = font
    c.textBaseline = 'middle'
    c.textAlign = 'center'
    c.fillStyle = '#000'
    c.fillRect(0, 0, canvas.width, canvas.height)
    c.fillStyle = '#fff'
    c.fillText(s, canvas.width / 2, canvas.height * 0.53, canvas.width)
    const texture = new THREE.CanvasTexture(canvas)
    texture.anisotropy = 4
    l = { texture, ratio: canvas.width / canvas.height }
    // Old words are thrown away now and then
    if (this.letters.size > 80) {
      this.letters.forEach(x => x.texture.dispose())
      this.letters.clear()
    }
    this.letters.set(s, l)
    return l
  }

  private put(q: Quad) {
    let m = this.pool[this.used]
    if (!m) {
      m = new THREE.Mesh(
        this.plane,
        new THREE.ShaderMaterial({
          vertexShader: FLAT_VERTEX,
          fragmentShader: QUAD_FRAGMENT,
          uniforms: { uMap: { value: null }, uColour: { value: new THREE.Vector3() }, uAlpha: { value: 1 }, uFrom: { value: -1 }, uTo: { value: 2 }, uShine: { value: 0 }, uEdge: { value: -9 }, uMode: { value: 0 } },
          transparent: true,
          depthTest: false,
          depthWrite: false,
          side: THREE.DoubleSide, // the cameras look at it upside down
        }),
      )
      m.frustumCulled = false
      this.pool.push(m)
      this.scene.add(m)
    }
    m.renderOrder = this.used++
    m.visible = true
    m.position.set(q.x, q.y, 0)
    m.scale.set(q.w, -q.h, 1)
    const u = m.material.uniforms
    u.uMap.value = q.map ?? null
    u.uMode.value = q.feed ? 2 : q.map ? 1 : 0
    u.uColour.value.set(...(q.colour ?? WHITE))
    u.uAlpha.value = q.alpha ?? 1
    u.uFrom.value = q.from ?? -1
    u.uTo.value = q.to ?? 2
    u.uShine.value = q.shine ?? 0
    u.uEdge.value = q.edge ?? -9
  }

  // Words centred on x, y; `tall` is the height of a line in metres
  private say(s: string, x: number, y: number, tall: number, more: Partial<Quad> & { widest?: number } = {}) {
    if (!s) return 0
    const { widest = 80, ...rest } = more
    const l = this.write(s)
    let h = tall * 1.28
    if (h * l.ratio > widest) h = widest / l.ratio
    this.put({ x, y, w: h * l.ratio, h, map: l.texture, ...rest })
    return h * l.ratio
  }

  // Figures that do not jump about as they change
  private count(s: string, x: number, y: number, tall: number, more: Partial<Quad> = {}) {
    const step = (c: string) => tall * (c === ':' ? 0.36 : 0.66)
    let at = x - s.split('').reduce((n, c) => n + step(c), 0) / 2
    for (const c of s) {
      const w = step(c)
      this.say(c, at + w / 2, y - (c === ':' ? tall * 0.06 : 0), tall, more)
      at += w
    }
  }

  private scenes: Record<string, (t: number, length: number, now: number) => void> = {
    welcome: (t, length) => {
      const { venue, words } = this.text!
      const a = hold(t, length)
      const run = ((t - 1.5) % 3.6) / 1.6
      for (const [y, tall, widest] of [[SIDE_TALL / 2, 3.4, 44], [SIDE_TALL + SCREEN_TALL / 2 + 0.2, 5.4, 66]] as const) {
        const lift = (1 - out((t - 0.15) / 0.9)) * tall
        this.say(venue, MID, y + lift, tall, { widest, alpha: a, shine: 0.9, edge: run, colour: [0.92, 0.95, 1] })
      }
      const greet = ['BIENVENIDOS', 'WELCOME', words.welcome]
      const word = greet[Math.floor(t / 2.4) % greet.length]
      const k = hold(t % 2.4, 2.4, 0.35)
      for (const side of [-1, 1]) this.say(word, MID + side * 34, SIDE_TALL / 2, 1.7, { widest: 20, alpha: a * k, colour: GOLD })
      this.say(word, MID, SIDE_TALL + 1.75, 1.5, { alpha: a * k, colour: GOLD })
      const w = 40 * out((t - 0.5) / 1.4)
      this.put({ x: MID, y: SIDE_TALL + SCREEN_TALL - 1.7, w, h: 0.12, colour: GOLD, alpha: a })
    },
    live: (t, length, now) => {
      const { words, venue } = this.text!
      const a = hold(t, length, 0.45)
      const blink = 0.45 + 0.55 * Number(now % 1.2 < 0.7)
      const tag = (x: number, y: number, tall: number) => {
        const w = this.write(words.live).ratio * tall * 1.28
        this.put({ x, y, w: w + tall * 1.7, h: tall * 1.5, colour: [0.75, 0.03, 0.05], alpha: a })
        this.put({ x: x - w / 2 - tall * 0.15, y, w: tall * 0.5, h: tall * 0.5, colour: WHITE, alpha: a * blink })
        this.say(words.live, x + tall * 0.4, y, tall, { alpha: a })
      }
      const picture = (x: number, y: number, h: number) => {
        const w = (h * 16) / 9
        this.put({ x, y, w: w + 0.24, h, colour: [0.75, 0.85, 1], alpha: a })
        if (this.feed) this.put({ x, y, w, h, map: this.feed, feed: true, colour: [this.exposure, this.exposure, this.exposure], alpha: a })
        else this.put({ x, y, w, h, colour: [0.02, 0.04, 0.14], alpha: a })
      }
      // The sides: two pictures with the score between them
      for (const side of [-1, 1]) {
        picture(MID + side * 26, SIDE_TALL / 2, SIDE_TALL)
        tag(MID + side * 38.4, SIDE_TALL / 2 - 1.1, 1.05)
        this.say(venue, MID + side * 38.4, SIDE_TALL / 2 + 1.1, 0.95, { widest: 11.5, alpha: a, colour: ICE })
      }
      this.board(MID, SIDE_TALL / 2, 2.6, a, now)
      // The ends: one large picture
      const y = SIDE_TALL + SCREEN_TALL / 2
      picture(MID, y, SCREEN_TALL)
      for (const side of [-1, 1]) {
        tag(MID + side * 20, y - 2.6, 1.5)
        this.say(venue, MID + side * 20, y + 0.2, 1.35, { widest: 17, alpha: a, colour: ICE })
        this.count(this.time(now), MID + side * 20, y + 2.8, 2.1, { alpha: a })
      }
    },
    score: (t, length, now) => {
      const { words } = this.text!
      const a = hold(t, length)
      const slide = (1 - out(t / 0.8)) * 14
      for (const [y, tall] of [[SIDE_TALL / 2, 3.4], [SIDE_TALL + 4.3, 4.6]] as const) {
        this.put({ x: MID, y, w: 62 * out(t / 0.6), h: tall * 1.35, colour: [0.01, 0.015, 0.05], alpha: 0.72 * a })
        this.say(words.home, MID - 20 - slide, y, tall * 0.72, { widest: 21, alpha: a })
        this.say(words.away, MID + 20 + slide, y, tall * 0.72, { widest: 21, alpha: a })
        this.count('0', MID - 4.4, y, tall, { alpha: a, colour: GOLD })
        this.say('–', MID, y, tall * 0.7, { alpha: a * 0.8 })
        this.count('0', MID + 4.4, y, tall, { alpha: a, colour: GOLD })
      }
      this.put({ x: MID, y: SIDE_TALL + 9.1, w: 96, h: 2.7, colour: [0.01, 0.015, 0.05], alpha: 0.72 * a })
      this.count(this.time(now), MID, SIDE_TALL + 9.2, 2.2, { alpha: a, colour: ICE })
      for (const side of [-1, 1]) {
        this.put({ x: MID + side * 38.5, y: SIDE_TALL / 2, w: 11, h: 3.4, colour: [0.01, 0.015, 0.05], alpha: 0.72 * a })
        this.count(this.time(now), MID + side * 38.5, SIDE_TALL / 2, 2.4, { alpha: a, colour: ICE })
        this.say(words.seats, MID + side * 33, SIDE_TALL + 9.2, 1.2, { widest: 26, alpha: a })
      }
    },
    noise: (t, length) => {
      const a = hold(t, length, 0.3)
      const beat = Math.pow(1 - ((t * 2.1) % 1), 2)
      const { noise } = this.text!.words
      const grow = 1 + 0.10 * beat
      for (const [y, tall, widest] of [[SIDE_TALL / 2, 3.1, 40], [SIDE_TALL + SCREEN_TALL / 2, 5, 62]] as const) {
        this.say(noise, MID + 0.12, y + 0.12, tall * grow, { widest: widest * grow, alpha: a, colour: [0, 0, 0.05] })
        this.say(noise, MID, y, tall * grow, { widest: widest * grow, alpha: a, colour: WHITE })
      }
    },
    seat: (t, length) => {
      const { seat, venue, words } = this.text!
      const a = hold(t, length)
      const lines = seat.length ? seat : [words.seats, venue]
      const run = ((t - 1) % 4) / 1.7
      const s = (1 - out(t / 0.9)) * 6
      this.say(lines[0], MID - 13 - s, SIDE_TALL / 2, 3, { widest: 24, alpha: a, colour: GOLD, shine: 0.6, edge: run })
      this.say(lines[1], MID + 13 + s, SIDE_TALL / 2, 2.4, { widest: 24, alpha: a })
      for (const side of [-1, 1]) this.say(words.yours, MID + side * 36, SIDE_TALL / 2, 1.3, { widest: 17, alpha: a, colour: ICE })
      this.say(words.yours, MID, SIDE_TALL + 1.9, 1.5, { widest: 50, alpha: a, colour: ICE })
      this.say(lines[0], MID, SIDE_TALL + 5 + s * 0.4, 4, { widest: 60, alpha: a, colour: GOLD, shine: 0.6, edge: run })
      this.say(lines[1], MID, SIDE_TALL + 8.8 + s * 0.4, 2.3, { widest: 60, alpha: a })
    },
    ad: (t, length) => {
      const { ads } = this.text!
      const a = hold(t, length)
      const run = ((t - 0.8) % 3) / 1.3
      const name = ads[1 + (Math.floor(this.clock / 86) % Math.max(1, ads.length - 1))] ?? ads[0]
      for (const [y, tall] of [[SIDE_TALL / 2 - 0.35, 3], [SIDE_TALL + 4.7, 4.8]] as const) {
        this.say(name, MID, y, tall * (0.94 + 0.06 * out(t / 2)), { widest: 60, alpha: a, shine: 0.8, edge: run })
        this.say(ads[0], MID, y + tall * 0.92, tall * 0.32, { alpha: a * out((t - 0.8) / 0.7), colour: WHITE })
      }
    },
  }

  private time(now: number) {
    const s = Math.floor(Math.max(0, now - this.kickoff)) % 2700
    return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
  }

  private board(x: number, y: number, tall: number, alpha: number, now: number) {
    const { words } = this.text!
    this.put({ x, y: y - 0.85, w: 25, h: tall * 1.15, colour: [0.01, 0.015, 0.05], alpha: 0.75 * alpha })
    this.say(words.home, x - 8.4, y - 0.85, tall * 0.5, { widest: 7.4, alpha })
    this.say(words.away, x + 8.4, y - 0.85, tall * 0.5, { widest: 7.4, alpha })
    this.count('0', x - 2.4, y - 0.85, tall * 0.9, { alpha, colour: GOLD })
    this.say('–', x, y - 0.85, tall * 0.6, { alpha })
    this.count('0', x + 2.4, y - 0.85, tall * 0.9, { alpha, colour: GOLD })
    this.count(this.time(now), x, y + 2, tall * 0.5, { alpha, colour: ICE })
  }

  private paint(renderer: THREE.WebGLRenderer, target: THREE.WebGLRenderTarget, camera: THREE.Camera) {
    for (let i = this.used; i < this.pool.length; i++) this.pool[i].visible = false
    renderer.setRenderTarget(target)
    renderer.render(this.scene, camera)
    this.used = 0
  }

  // `now` in seconds; `still` shows one settled picture for people who prefer less motion
  render(renderer: THREE.WebGLRenderer, now: number, still: boolean, exposure: number) {
    if (!this.text || (still && this.last >= 0)) return
    if (!this.started) {
      this.started = now
      this.kickoff = now - 754 // the match is already under way
    }
    this.last = now
    this.exposure = exposure
    this.clock = still ? 4 : now - this.started
    const u = this.back.material.uniforms
    const before = renderer.getRenderTarget()
    const [scene, next] = this.where(this.clock)

    u.uBoard.value = false
    u.uT.value = this.clock % 3600
    u.uNow.value = scene.style
    u.uNext.value = next ? next.style : scene.style
    u.uWipe.value = next ? clamp(1 + next.at / 0.7) : 0
    u.uBeat.value = Math.pow(1 - ((scene.at * 2.1) % 1), 2)
    this.scenes[scene.name](scene.at, scene.length, now)
    this.paint(renderer, this.screen, this.camera)

    // The boards: each advert stays seven seconds
    const { ads } = this.text
    const turn = this.clock / 7
    const i = Math.floor(turn)
    const roll = clamp(((turn % 1) * 7 - 6.3) / 0.7)
    u.uBoard.value = true
    u.uNow.value = i % 4
    u.uNext.value = (i + 1) % 4
    u.uWipe.value = roll
    const strip = (k: number, y: number) => {
      const s = ads[k % ads.length]
      const colour: Rgb = k % 4 === 1 ? [0.02, 0.05, 0.25] : WHITE
      const n = 3
      for (let j = 0; j < n; j++) this.say(s, ((j + 0.5) * BOARD_TILE) / n, y, BOARD_TALL * 0.6, { widest: (BOARD_TILE / n) * 0.86, colour })
    }
    strip(i, BOARD_TALL / 2 - roll * BOARD_TALL)
    if (roll > 0) strip(i + 1, BOARD_TALL * 1.5 - roll * BOARD_TALL)
    this.paint(renderer, this.boards, this.boardCamera)
    this.average.material.uniforms.uLed.value = this.power
    renderer.setRenderTarget(this.mean)
    renderer.render(this.average, this.camera)
    renderer.setRenderTarget(before)
  }

  dispose() {
    this.letters.forEach(x => x.texture.dispose())
    this.pool.forEach(m => m.material.dispose())
    this.back.material.dispose()
    this.plane.dispose()
    this.screen.dispose()
    this.boards.dispose()
    this.mean.dispose()
    this.average.material.dispose()
    this.average.geometry.dispose()
  }
}
