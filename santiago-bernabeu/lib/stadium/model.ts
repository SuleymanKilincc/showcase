// Loads the stadium packed by scripts/stadium/export.py and answers questions about its seats.
// Coordinates are three.js ones: x south, y up, z west (the pitch is centred on the origin).

type Ref = [offset: number, count: number, channels: number, type: 'u8' | 'i8' | 'u16' | 'u32' | 'f32', delta: number]

export type MeshData = {
  name: string
  material: string
  position: Float32Array
  normal: Int8Array
  index: Uint32Array
  lightUv?: Float32Array // into the light atlas, or the pitch's own light picture
  lit: boolean // takes its light per vertex, from LightValues
  uv?: Float32Array // metres, for LEDs, nets and slats
}

export type SeatMesh = {
  position: Float32Array
  normal: Float32Array
  index: Uint32Array
  zoneA: Uint8Array
  zoneB: Uint8Array
  ao: Uint8Array
  part: Uint8Array
}

export type Stand = 'west' | 'east' | 'north' | 'south'

export type Section = {
  id: number // place in the list
  n: number // printed number, e.g. 523
  stand: Stand
  ring: number
  rows: number
  first: number
  count: number
  t: [number, number]
  d: [number, number]
  z: [number, number]
}

export type StadiumModel = {
  meshes: MeshData[]
  seatMeshes: SeatMesh[]
  seats: {
    count: number
    position: Float32Array
    yaw: Float32Array // direction that points away from the pitch, as an angle in the ground plane
    row: Uint8Array
    number: Uint8Array
  }
  sections: Section[]
  lights: number[][] // x, y, z, aim x, y, z, watts, cone angle, radius, r, g, b (still in Blender's axes)
  albedo: Record<string, [number, number, number]>
  emit: Record<string, [number, number, number]>
  lightMax: number
  gamma: number
  suns: Record<string, { dir: [number, number, number]; light: [number, number, number] }> // direction in Blender's axes
  skies: Record<string, number> // the value that white stands for in each sky
  lightSets: Record<string, LightRefs>
  envMax: number
  eye: number
  curve: { a: number; b: number; r: number; arc: number }
}

export type LightRefs = { verts: Record<string, Ref>; seats: Ref; tint: Ref }
// The light of one source on everything that has no light picture
export type LightValues = {
  verts: Record<string, Uint8Array> // encoded, per vertex
  seats: Uint8Array // six encoded values per seat, see seat_mesh in geo.py
  tint: Uint8Array // share of red, green and blue
}

const BASE = '/showcase/bernabeu'
export const asset = (name: string) => `${BASE}/${name}`

async function fetchWithProgress(url: string, onBytes: (n: number) => void, signal?: AbortSignal) {
  const response = await fetch(url, { signal })
  if (!response.ok || !response.body) throw new Error(`${url}: ${response.status}`)
  const reader = response.body.getReader()
  const chunks: Uint8Array<ArrayBuffer>[] = []
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    onBytes(value.length)
  }
  return new Blob(chunks)
}

async function gunzip(blob: Blob) {
  const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer())
  // Some servers unpack gzip on the way
  if (head[0] !== 0x1f || head[1] !== 0x8b) return blob.arrayBuffer()
  return new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}

// Streams are stored channel by channel, with the bytes of each number split into planes and,
// where that helps, as differences from the previous value.
function read(buffer: ArrayBuffer, [offset, count, channels, type, delta]: Ref) {
  const total = count * channels
  if (type === 'u8' || type === 'i8') {
    const src = new Uint8Array(buffer, offset, total)
    const out = new Uint8Array(total)
    for (let c = 0; c < channels; c++) {
      let run = 0
      for (let i = 0; i < count; i++) {
        const v = src[c * count + i]
        run = delta ? (run + v) & 255 : v
        out[i * channels + c] = run
      }
    }
    return type === 'i8' ? new Int8Array(out.buffer) : out
  }
  const width = type === 'u16' ? 2 : 4
  const src = new Uint8Array(buffer, offset, total * width)
  const out = type === 'u16' ? new Uint16Array(total) : new Uint32Array(total)
  for (let c = 0; c < channels; c++) {
    let run = 0
    for (let i = 0; i < count; i++) {
      const k = c * count + i
      let v = src[k] | (src[total + k] << 8)
      if (width === 4) v = (v | (src[2 * total + k] << 16) | (src[3 * total + k] << 24)) >>> 0
      run = delta ? run + v : v
      out[i * channels + c] = run // the typed array wraps round, as the packer did
      if (delta) run = out[i * channels + c]
    }
  }
  return type === 'f32' ? new Float32Array(out.buffer) : out
}

function unpackPositions(buffer: ArrayBuffer, ref: Ref, min: number[], span: number[]) {
  const q = read(buffer, ref) as Uint16Array
  const out = new Float32Array(q.length)
  for (let i = 0; i < q.length; i++) out[i] = min[i % 3] + (q[i] / 65535) * span[i % 3]
  return out
}

let cached: Promise<StadiumModel> | null = null

export function loadModel(onProgress?: (share: number) => void): Promise<StadiumModel> {
  if (!cached) {
    cached = fetchModel(onProgress)
    cached.catch(() => (cached = null))
  }
  return cached
}

/* eslint-disable @typescript-eslint/no-explicit-any */
async function fetchModel(onProgress?: (share: number) => void): Promise<StadiumModel> {
  const EXPECTED = 0.78e6 // bytes of both files together
  let got = 0
  const count = (n: number) => {
    got += n
    onProgress?.(Math.min(1, got / EXPECTED))
  }
  const [jsonBlob, dat] = await Promise.all([fetchWithProgress(asset('model.json'), count), fetchWithProgress(asset('model.dat'), count)])
  const meta: any = JSON.parse(await jsonBlob.text())
  const buffer = await gunzip(dat)
  const u8 = (ref: Ref) => read(buffer, ref) as Uint8Array
  const f32 = (ref: Ref) => read(buffer, ref) as Float32Array

  const lamps: LightRefs = meta.lightSets.lamps
  const meshes: MeshData[] = meta.meshes.map((m: any) => {
    const out: MeshData = {
      name: m.name,
      material: m.material,
      position: unpackPositions(buffer, m.pos, m.min, m.span),
      normal: read(buffer, m.nrm) as Int8Array,
      index: read(buffer, m.idx) as Uint32Array,
      lit: m.name in lamps.verts,
    }
    if (m.lm) out.lightUv = Float32Array.from(read(buffer, m.lm) as Uint16Array, v => v / 65535)
    if (m.uv) out.uv = f32(m.uv)
    return out
  })
  const s = meta.seats
  return {
    meshes,
    seatMeshes: meta.seatMeshes.map((m: any) => ({
      position: f32(m.pos),
      normal: f32(m.nrm),
      index: read(buffer, m.idx) as Uint32Array,
      zoneA: u8(m.zoneA),
      zoneB: u8(m.zoneB),
      ao: u8(m.ao),
      part: u8(m.part),
    })),
    seats: {
      count: s.count,
      position: unpackPositions(buffer, s.pos, s.min, s.span),
      yaw: Float32Array.from(read(buffer, s.yaw) as Uint16Array, v => (v / 65535) * Math.PI * 2 - Math.PI),
      row: u8(s.row),
      number: u8(s.number),
    },
    sections: meta.sections.map((x: any, id: number) => ({ id, ...x })),
    lights: meta.lights,
    albedo: meta.albedo,
    emit: meta.emit,
    lightMax: meta.lightMax,
    gamma: meta.gamma,
    suns: meta.suns,
    skies: meta.skies,
    lightSets: meta.lightSets,
    envMax: meta.envMax,
    eye: meta.eye,
    curve: meta.curve,
  }
}
/* eslint-enable @typescript-eslint/no-explicit-any */

const values = new Map<string, Promise<LightValues>>()

export function loadLight(model: StadiumModel, name: string): Promise<LightValues> {
  let got = values.get(name)
  if (!got) {
    got = (async () => {
      const response = await fetch(asset(`light/${name}.dat`))
      if (!response.ok) throw new Error(`light ${name}: ${response.status}`)
      const buffer = await gunzip(await response.blob())
      const refs = model.lightSets[name]
      const u8 = (ref: Ref) => read(buffer, ref) as Uint8Array
      return { verts: Object.fromEntries(Object.entries(refs.verts).map(([k, ref]) => [k, u8(ref)])), seats: u8(refs.seats), tint: u8(refs.tint) }
    })()
    got.catch(() => values.delete(name))
    values.set(name, got)
  }
  return got
}

// ------------------------------------------------------------------ the bowl's curve

// The same closed curve as geo.py: `t` runs round the stadium from the middle of the west side
// towards the south, `d` is the distance outwards from the first row. Returns ground coordinates
// with x south and y east.
export function curvePoint(c: StadiumModel['curve'], t: number, d: number): [number, number] {
  const sx = c.a - c.r
  const sy = c.b - c.r
  const t1 = sx
  const t2 = t1 + c.arc
  const t3 = t2 + 2 * sy
  const t4 = t3 + c.arc
  const th = t4 + sx
  let w = ((t + th) % (2 * th) + 2 * th) % (2 * th) - th
  const sign = w < 0 ? -1 : 1
  w = Math.abs(w)
  let x: number, y: number, nx: number, ny: number
  if (w <= t1) [x, y, nx, ny] = [w, -c.b, 0, -1]
  else if (w <= t2) {
    const a = -Math.PI / 2 + ((w - t1) / c.arc) * (Math.PI / 2)
    ;[nx, ny] = [Math.cos(a), Math.sin(a)]
    ;[x, y] = [sx + c.r * nx, -sy + c.r * ny]
  } else if (w <= t3) [x, y, nx, ny] = [c.a, -sy + (w - t2), 1, 0]
  else if (w <= t4) {
    const a = ((w - t3) / c.arc) * (Math.PI / 2)
    ;[nx, ny] = [Math.cos(a), Math.sin(a)]
    ;[x, y] = [sx + c.r * nx, sy + c.r * ny]
  } else [x, y, nx, ny] = [sx - (w - t4), c.b, 0, 1]
  return [(x + nx * d) * sign, y + ny * d]
}

// ------------------------------------------------------------------ seats

export type SeatView = {
  index: number
  section: Section
  row: number
  number: number
  eye: [number, number, number]
  yaw: number // heading that faces the pitch squarely
  toCentre: number // metres to the centre spot
  toPitch: number // metres to the nearest line of the pitch
  height: number // eye height above the grass
}

export function seatAt(model: StadiumModel, index: number): SeatView {
  const { position, yaw, row, number } = model.seats
  const section = model.sections.find(s => index >= s.first && index < s.first + s.count)!
  const out = yaw[index]
  // Eyes sit a little in front of the back rest
  const x = position[index * 3] - Math.cos(out) * 0.12
  const y = position[index * 3 + 1] + model.eye
  const z = position[index * 3 + 2] + Math.sin(out) * 0.12
  const dx = Math.max(0, Math.abs(x) - 52.5)
  const dz = Math.max(0, Math.abs(z) - 34)
  return {
    index,
    section,
    row: row[index],
    number: number[index],
    eye: [x, y, z],
    yaw: out + Math.PI,
    toCentre: Math.hypot(x, y, z),
    toPitch: Math.hypot(dx, y, dz),
    height: y,
  }
}

export function findSeat(model: StadiumModel, sector: number, row: number, seat: number): number {
  const s = model.sections.find(x => x.n === sector)
  if (!s) return -1
  for (let i = s.first; i < s.first + s.count; i++) if (model.seats.row[i] === row && model.seats.number[i] === seat) return i
  return -1
}
