// Renders the skies of clouds.html in a headless browser, which is the one GPU renderer every
// machine here has. Usage: node scripts/stadium/sky/clouds.mjs SKY_DIR [draft|final] [name ...]
// Reads air-*.bin and air.json (from sky_air.py), writes sky-NAME.bin: float32 RGB, rows from the
// horizon up, columns as in Blender's panoramas.
import { spawn } from 'node:child_process'
import { createServer } from 'node:http'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const dir = resolve(process.argv[2])
const draft = process.argv[3] !== 'final'
const only = process.argv.slice(4)
const here = dirname(fileURLToPath(import.meta.url))
const browser = process.env.BROWSER_EXE ?? 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
const air = JSON.parse(readFileSync(join(dir, 'air.json')))
const { jobs } = await import('./skies.mjs')

const server = createServer((req, res) => {
  const body = []
  req.on('data', d => body.push(d)).on('end', () => {
    if (req.url.startsWith('/save/')) writeFileSync(join(dir, `sky-${req.url.slice(6).replace(/[^\w-]/g, '')}.bin`), Buffer.concat(body))
    try {
      if (req.url === '/') res.setHeader('content-type', 'text/html').end(readFileSync(join(here, 'clouds.html')))
      else if (req.url.startsWith('/sky/')) res.end(readFileSync(join(dir, req.url.slice(5).replace(/[^\w.-]/g, ''))))
      else res.end('ok')
    } catch { res.writeHead(404).end() }
  })
})
await new Promise(r => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}/`
const profile = mkdtempSync(join(tmpdir(), 'sky-'))
const edge = spawn(browser, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--force_high_performance_gpu', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] })
const port = await new Promise(r => edge.stderr.on('data', d => { const m = /127\.0\.0\.1:(\d+)/.exec(String(d)); if (m) r(m[1]) }))
const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page')
const ws = new WebSocket(page.webSocketDebuggerUrl)
await new Promise(r => (ws.onopen = r))
let id = 0
const open = new Map()
ws.onmessage = e => { const m = JSON.parse(e.data); open.get(m.id)?.(m) }
const send = (method, params = {}) => new Promise(r => { open.set(++id, r); ws.send(JSON.stringify({ id, method, params })) })
const js = async expression => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })
  if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description)
  return r.result.result.value
}
try {
  await send('Page.navigate', { url: base })
  while (!(await js('window.ready === true'))) await new Promise(r => setTimeout(r, 100))
  for (const job of jobs(air)) {
    if (only.length && !only.includes(job.name)) continue
    const t = Date.now()
    const size = draft ? [1024, 256] : job.size
    const error = await js(`render(${JSON.stringify({ ...job, size, spp: draft ? 4 : job.spp })})`)
    console.log(job.name, size.join('x'), `${((Date.now() - t) / 1000).toFixed(1)} s`, error ? `GL error ${error}` : '')
  }
} finally {
  await send('Browser.close').catch(() => {})
  await new Promise(r => setTimeout(r, 1000))
  edge.kill()
  server.close()
  try { rmSync(profile, { recursive: true, force: true }) } catch {}
}
process.exit(0)
