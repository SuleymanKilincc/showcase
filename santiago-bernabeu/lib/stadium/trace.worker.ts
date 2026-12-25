// Prepares the stadium for ray tracing, off the main thread: merges every mesh and seat into one
// triangle soup and builds a bounding volume hierarchy over it.
//
// Two hierarchies share the same textures: the stadium with simple far seats (built once) and the
// detailed seats near the viewer (rebuilt when they pick another seat).

export type TraceMesh = {
  id: number
  position: Float32Array
  normal: Int8Array
  index: Uint32Array
  lightUv?: Float32Array
  light?: Uint8Array
  uv?: Float32Array
}
export type TraceSeatMesh = {
  position: Float32Array
  normal: Float32Array
  index: Uint32Array
  zoneA: Uint8Array
  zoneB: Uint8Array
  ao: Uint8Array
  part: Uint8Array
}
export type TraceSeats = { count: number; position: Float32Array; yaw: Float32Array; light: Uint8Array; tint: Uint8Array }
export type TraceInit = { type: 'init'; meshes: TraceMesh[]; seats: TraceSeats; seatMeshes: TraceSeatMesh[]; seatId: number; gamma: number }
// Another time of day: the same places, other light
export type TraceLight = { type: 'light'; ticket: number; meshes: (Uint8Array | undefined)[]; light: Uint8Array; tint: Uint8Array }
export type TraceNear = { type: 'near'; ticket: number; close: Uint32Array; middle: Uint32Array }

// nodes: 4 texels each. tris: 3 texels each. verts: 1 texel each.
export type Pack = { nodes: Float32Array; tris: Float32Array; verts: Uint32Array; root: number }
export type TraceReply = { type: 'world'; pack: Pack } | { type: 'light'; ticket: number; light: Uint32Array } | { type: 'near'; ticket: number; pack: Pack; hidden: Uint32Array }

const MAX_LEAF = 4
const BINS = 12

const f32 = new Float32Array(1)
const bits = new Uint32Array(f32.buffer)
const floatBits = (v: number) => {
  f32[0] = v
  return bits[0]
}
const part = (v: number, top: number) => Math.round(Math.max(0, Math.min(1, v)) * top)
const snorm = (v: number) => Math.round(Math.max(-1, Math.min(1, v)) * 127) & 255

// Vertices: x = normal and material, y = light (three bytes, or a place in the light map), z and w = texture place
class Soup {
  position: Float32Array
  verts: Uint32Array
  index: Uint32Array
  v = 0
  i = 0
  constructor(vertices: number, indices: number) {
    this.position = new Float32Array(vertices * 3)
    this.verts = new Uint32Array(vertices * 4)
    this.index = new Uint32Array(indices)
  }

  addMesh(m: TraceMesh) {
    const n = m.position.length / 3
    this.position.set(m.position, this.v * 3)
    for (let k = 0; k < n; k++) {
      const o = (this.v + k) * 4
      this.verts[o] = ((m.normal[k * 3] & 255) | ((m.normal[k * 3 + 1] & 255) << 8) | ((m.normal[k * 3 + 2] & 255) << 16) | (m.id << 24)) >>> 0
      if (m.light) this.verts[o + 1] = m.light[k * 3] | (m.light[k * 3 + 1] << 8) | (m.light[k * 3 + 2] << 16)
      else if (m.lightUv) this.verts[o + 1] = (Math.round(m.lightUv[k * 2] * 65535) | (Math.round(m.lightUv[k * 2 + 1] * 65535) << 16)) >>> 0
      if (m.uv) {
        this.verts[o + 2] = floatBits(m.uv[k * 2])
        this.verts[o + 3] = floatBits(m.uv[k * 2 + 1])
      }
    }
    for (let k = 0; k < m.index.length; k++) this.index[this.i + k] = m.index[k] + this.v
    this.v += n
    this.i += m.index.length
  }

  addSeat(seats: TraceSeats, s: number, m: TraceSeatMesh, id: number, gamma: number) {
    const n = m.position.length / 3
    seatLight(seats, s, m, gamma, this.verts, this.v * 4 + 1, 4)
    const bx = Math.cos(seats.yaw[s])
    const bz = -Math.sin(seats.yaw[s])
    const rx = bz
    const rz = -bx
    const [px, py, pz] = [seats.position[s * 3], seats.position[s * 3 + 1], seats.position[s * 3 + 2]]
    const raw = Math.sin(px * 12.9898 + pz * 78.233) * 43758.5453
    const seed = floatBits(raw - Math.floor(raw))
    for (let k = 0; k < n; k++) {
      const [x, y, z] = [m.position[k * 3], m.position[k * 3 + 1], m.position[k * 3 + 2]]
      const [nx, ny, nz] = [m.normal[k * 3], m.normal[k * 3 + 1], m.normal[k * 3 + 2]]
      const p = (this.v + k) * 3
      this.position[p] = px + rx * x + bx * z
      this.position[p + 1] = py + y
      this.position[p + 2] = pz + rz * x + bz * z
      const o = (this.v + k) * 4
      this.verts[o] = (snorm(rx * nx + bx * nz) | (snorm(ny) << 8) | (snorm(rz * nx + bz * nz) << 16) | ((id + m.part[k]) << 24)) >>> 0
      this.verts[o + 2] = seed
      this.verts[o + 3] = (part(x + 0.5, 2047) | (part(y, 2047) << 11) | (part(z + 0.5, 1023) << 22)) >>> 0
    }
    for (let k = 0; k < m.index.length; k++) this.index[this.i + k] = m.index[k] + this.v
    this.v += n
    this.i += m.index.length
  }
}
const zones = new Float64Array(6)

// The light on every vertex of one seat, as three bytes, written to every `step`-th place of `out`
function seatLight(seats: Pick<TraceSeats, 'light' | 'tint'>, s: number, m: TraceSeatMesh, gamma: number, out: Uint32Array, from: number, step: number) {
  const zone = zones
  for (let z = 0; z < 6; z++) zone[z] = Math.pow(seats.light[s * 6 + z] / 255, gamma)
  const inv = 1 / gamma
  const r = Math.pow((seats.tint[s * 3] / 255) * 3, inv) * 255
  const g = Math.pow((seats.tint[s * 3 + 1] / 255) * 3, inv) * 255
  const b = Math.pow(Math.max(0, 3 - (seats.tint[s * 3] + seats.tint[s * 3 + 1]) / 85), inv) * 255
  const n = m.ao.length
  for (let k = 0; k < n; k++) {
    const { zoneA: p, zoneB: q } = m
    const lum = ((p[k * 3] * zone[0] + p[k * 3 + 1] * zone[1] + p[k * 3 + 2] * zone[2] + q[k * 3] * zone[3] + q[k * 3 + 1] * zone[4] + q[k * 3 + 2] * zone[5]) / 255) * (m.ao[k] / 127)
    const e = Math.pow(Math.max(0, lum), inv)
    out[from + k * step] = Math.min(255, Math.round(e * r)) | (Math.min(255, Math.round(e * g)) << 8) | (Math.min(255, Math.round(e * b)) << 16)
  }
}

// A child is a node number, or for a leaf -(first * 8 + count) - 1
function build(soup: Soup): Pack & { order: Uint32Array } {
  const n = soup.i / 3
  const { position, index } = soup
  const box = new Float32Array(n * 6)
  const mid = new Float32Array(n * 3)
  for (let t = 0; t < n; t++) {
    for (let a = 0; a < 3; a++) {
      const p = position[index[t * 3] * 3 + a]
      const q = position[index[t * 3 + 1] * 3 + a]
      const r = position[index[t * 3 + 2] * 3 + a]
      const lo = Math.min(p, q, r)
      const hi = Math.max(p, q, r)
      box[t * 6 + a] = lo
      box[t * 6 + 3 + a] = hi
      mid[t * 3 + a] = (lo + hi) / 2
    }
  }
  const order = new Uint32Array(n)
  for (let t = 0; t < n; t++) order[t] = t
  let nodes = new Float32Array(Math.ceil(n / 2) * 16 + 64)
  let count = 0

  const binCount = new Uint32Array(BINS)
  const binBox = new Float64Array(BINS * 6)
  const right = new Float64Array(BINS)
  const run = new Float64Array(6)
  const area = (b: Float64Array) => {
    const [x, y, z] = [b[3] - b[0], b[4] - b[1], b[5] - b[2]]
    return x * y + y * z + z * x
  }
  const clear = (b: Float64Array) => {
    b[0] = b[1] = b[2] = Infinity
    b[3] = b[4] = b[5] = -Infinity
  }

  // Returns the child reference and leaves the bounds in `out`
  const split = (start: number, end: number, out: Float64Array): number => {
    clear(out)
    const c = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]
    for (let k = start; k < end; k++) {
      const t = order[k]
      for (let a = 0; a < 3; a++) {
        if (box[t * 6 + a] < out[a]) out[a] = box[t * 6 + a]
        if (box[t * 6 + 3 + a] > out[3 + a]) out[3 + a] = box[t * 6 + 3 + a]
        const m = mid[t * 3 + a]
        if (m < c[a]) c[a] = m
        if (m > c[3 + a]) c[3 + a] = m
      }
    }
    const size = end - start
    if (size <= MAX_LEAF) return -(start * 8 + size) - 1

    let axis = 0
    for (let a = 1; a < 3; a++) if (c[3 + a] - c[a] > c[3 + axis] - c[axis]) axis = a
    let best = Infinity
    let bestAxis = axis
    let bestBin = 0
    for (let a = 0; a < 3; a++) {
      // Large nodes only try their longest side: nearly as good and three times as fast
      if (size > 8192 && a !== axis) continue
      const span = c[3 + a] - c[a]
      if (span < 1e-6) continue
      binCount.fill(0)
      for (let b = 0; b < BINS; b++) for (let e = 0; e < 6; e++) binBox[b * 6 + e] = e < 3 ? Infinity : -Infinity
      const scale = BINS / span
      for (let k = start; k < end; k++) {
        const t = order[k]
        const b = Math.min(BINS - 1, ((mid[t * 3 + a] - c[a]) * scale) | 0)
        binCount[b]++
        const o = b * 6
        for (let e = 0; e < 3; e++) {
          if (box[t * 6 + e] < binBox[o + e]) binBox[o + e] = box[t * 6 + e]
          if (box[t * 6 + 3 + e] > binBox[o + 3 + e]) binBox[o + 3 + e] = box[t * 6 + 3 + e]
        }
      }
      clear(run)
      let seen = 0
      for (let b = BINS - 1; b > 0; b--) {
        seen += binCount[b]
        for (let e = 0; e < 3; e++) {
          run[e] = Math.min(run[e], binBox[b * 6 + e])
          run[3 + e] = Math.max(run[3 + e], binBox[b * 6 + 3 + e])
        }
        right[b] = seen ? area(run) * seen : 0
      }
      clear(run)
      seen = 0
      for (let b = 0; b < BINS - 1; b++) {
        seen += binCount[b]
        for (let e = 0; e < 3; e++) {
          run[e] = Math.min(run[e], binBox[b * 6 + e])
          run[3 + e] = Math.max(run[3 + e], binBox[b * 6 + 3 + e])
        }
        if (!seen || seen === size) continue
        const cost = area(run) * seen + right[b + 1]
        if (cost < best) {
          best = cost
          bestAxis = a
          bestBin = b + 1
        }
      }
    }
    let cut = (start + end) >> 1
    if (best < Infinity) {
      const scale = BINS / (c[3 + bestAxis] - c[bestAxis])
      let i = start
      let j = end - 1
      while (i <= j) {
        const t = order[i]
        if (Math.min(BINS - 1, ((mid[t * 3 + bestAxis] - c[bestAxis]) * scale) | 0) < bestBin) i++
        else {
          order[i] = order[j]
          order[j] = t
          j--
        }
      }
      if (i > start && i < end) cut = i
    }
    const me = count++
    if ((me + 1) * 16 > nodes.length) {
      const grown = new Float32Array(nodes.length * 2)
      grown.set(nodes)
      nodes = grown
    }
    const b = new Float64Array(6)
    const l = split(start, cut, b)
    // Texels: left low corner + left child, left high corner + right child, right low corner, right high corner
    nodes.set([b[0], b[1], b[2], l, b[3], b[4], b[5]], me * 16)
    const r = split(cut, end, b)
    nodes.set([r, b[0], b[1], b[2], 0, b[3], b[4], b[5], 0], me * 16 + 7)
    return me
  }
  const root = split(0, n, new Float64Array(6))

  const tris = new Float32Array(n * 12)
  for (let k = 0; k < n; k++) {
    const t = order[k]
    for (let c = 0; c < 3; c++) {
      const v = index[t * 3 + c]
      tris[k * 12 + c * 4] = position[v * 3]
      tris[k * 12 + c * 4 + 1] = position[v * 3 + 1]
      tris[k * 12 + c * 4 + 2] = position[v * 3 + 2]
      tris[k * 12 + c * 4 + 3] = v
    }
  }
  return { nodes: nodes.slice(0, count * 16), tris, verts: soup.verts, root, order }
}

let data: TraceInit
let seatTris: Uint32Array // where each far seat's triangles ended up
let perSeat = 0
let column: Uint32Array // the light word of every vertex
let spans: number[] = [] // vertices in each mesh

const post = (reply: TraceReply, transfer: Transferable[]) => (self as unknown as Worker).postMessage(reply, transfer)

self.onmessage = (event: MessageEvent<TraceInit | TraceNear | TraceLight>) => {
  const msg = event.data
  if (msg.type === 'init') {
    data = msg
    const far = data.seatMeshes[2]
    let v = (far.position.length / 3) * data.seats.count
    let i = far.index.length * data.seats.count
    for (const m of data.meshes) {
      v += m.position.length / 3
      i += m.index.length
    }
    const soup = new Soup(v, i)
    for (const m of data.meshes) soup.addMesh(m)
    const firstTri = soup.i / 3
    for (let s = 0; s < data.seats.count; s++) soup.addSeat(data.seats, s, far, data.seatId, data.gamma)
    column = new Uint32Array(soup.v)
    for (let k = 0; k < soup.v; k++) column[k] = soup.verts[k * 4 + 1]
    spans = data.meshes.map(m => m.position.length / 3)
    data.meshes = []
    const { order, ...pack } = build(soup)
    perSeat = far.index.length / 3
    seatTris = new Uint32Array(data.seats.count * perSeat)
    for (let k = 0; k < order.length; k++) if (order[k] >= firstTri) seatTris[order[k] - firstTri] = k
    post({ type: 'world', pack }, [pack.nodes.buffer, pack.tris.buffer, pack.verts.buffer])
    return
  }
  if (msg.type === 'light') {
    data.seats.light = msg.light
    data.seats.tint = msg.tint
    let v = 0
    msg.meshes.forEach((light, i) => {
      if (light) for (let k = 0; k < spans[i]; k++) column[v + k] = light[k * 3] | (light[k * 3 + 1] << 8) | (light[k * 3 + 2] << 16)
      v += spans[i]
    })
    const far = data.seatMeshes[2]
    for (let s = 0; s < data.seats.count; s++, v += far.ao.length) seatLight(msg, s, far, data.gamma, column, v, 1)
    const light = column.slice()
    post({ type: 'light', ticket: msg.ticket, light }, [light.buffer])
    return
  }
  const [a, b] = data.seatMeshes
  const { close, middle } = msg
  const soup = new Soup((a.position.length / 3) * close.length + (b.position.length / 3) * middle.length, a.index.length * close.length + b.index.length * middle.length)
  close.forEach(s => soup.addSeat(data.seats, s, a, data.seatId, data.gamma))
  middle.forEach(s => soup.addSeat(data.seats, s, b, data.seatId, data.gamma))
  const { order: _, ...pack } = build(soup)
  const hidden = new Uint32Array((close.length + middle.length) * perSeat)
  let h = 0
  for (const list of [close, middle]) list.forEach(s => {
    for (let k = 0; k < perSeat; k++) hidden[h++] = seatTris[s * perSeat + k]
  })
  post({ type: 'near', ticket: msg.ticket, pack, hidden }, [pack.nodes.buffer, pack.tris.buffer, pack.verts.buffer, hidden.buffer])
}
