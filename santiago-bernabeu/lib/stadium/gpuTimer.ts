// Measures how long the graphics card works on something. The time between frames says little:
// a browser may hold frames back on a card that is almost idle.
type Ext = { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number }

export class GpuTimer {
  private gl: WebGL2RenderingContext
  private ext: Ext | null
  private free: WebGLQuery[] = []
  private waiting: { query: WebGLQuery; done: (ms: number) => void }[] = []
  private open: WebGLQuery | null = null

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl
    this.ext = gl.getExtension('EXT_disjoint_timer_query_webgl2') as Ext | null
  }

  get works() {
    return this.ext !== null
  }

  begin() {
    if (!this.ext || this.open || this.waiting.length > 6) return
    const query = this.free.pop() ?? this.gl.createQuery()
    if (!query) return
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, query)
    this.open = query
  }

  end(done: (ms: number) => void) {
    if (!this.ext || !this.open) return
    this.gl.endQuery(this.ext.TIME_ELAPSED_EXT)
    this.waiting.push({ query: this.open, done })
    this.open = null
  }

  // Call once a frame: results arrive a few frames late
  poll() {
    if (!this.ext || !this.waiting.length) return
    const { gl } = this
    if (gl.getParameter(this.ext.GPU_DISJOINT_EXT)) {
      for (const w of this.waiting) this.free.push(w.query)
      this.waiting = []
      return
    }
    while (this.waiting.length && gl.getQueryParameter(this.waiting[0].query, gl.QUERY_RESULT_AVAILABLE)) {
      const { query, done } = this.waiting.shift()!
      done(gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6)
      this.free.push(query)
    }
  }
}
