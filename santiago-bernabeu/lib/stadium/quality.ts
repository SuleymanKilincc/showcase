import type { Quality } from './engine'

const KEY = 'stadium-quality'

export function hasWebGL2() {
  try {
    const gl = document.createElement('canvas').getContext('webgl2')
    gl?.getExtension('WEBGL_lose_context')?.loseContext()
    return gl !== null
  } catch {
    return false
  }
}

function cardName() {
  try {
    const gl = document.createElement('canvas').getContext('webgl2')
    if (!gl) return ''
    const info = gl.getExtension('WEBGL_debug_renderer_info')
    const name = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER))
    gl.getExtension('WEBGL_lose_context')?.loseContext()
    return name
  } catch {
    return ''
  }
}

// A first guess, which never is Extreme; the switch on the page overrules it and is remembered
export function pickQuality(): Quality {
  try {
    const saved = localStorage.getItem(KEY)
    if (saved === 'low' || saved === 'high' || saved === 'ultra' || saved === 'extreme') return saved
  } catch {}
  const card = cardName()
  const cores = navigator.hardwareConcurrency || 4
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8
  if (/swiftshader|llvmpipe|software|basic render/i.test(card)) return 'low'
  if (window.matchMedia('(pointer: coarse)').matches) {
    if (/apple/i.test(card)) return cores >= 6 ? 'high' : 'low'
    return /adreno \(tm\) [78]\d\d|mali-g7[1-9]|mali-g[67]1\d|immortalis|xclipse/i.test(card) && memory >= 8 ? 'high' : 'low'
  }
  if (/rtx|radeon rx [6-9]\d{3}|arc\(tm\) [ab]\d|apple m\d (pro|max|ultra)/i.test(card)) return 'ultra'
  if (/hd graphics|uhd graphics [56]\d\d\b/i.test(card) || cores < 4 || memory < 4) return 'low'
  return 'high'
}

export function rememberQuality(quality: Quality) {
  try {
    localStorage.setItem(KEY, quality)
  } catch {}
}
