// One depth picture of the whole stadium from the sun's side. Nothing in the stadium moves, so it is
// drawn once per sun position (and when the seats round the viewer change) and costs nothing after.
import * as THREE from 'three'
import { SHADOW_FRAGMENT, SHADOW_SEAT_VERTEX, SHADOW_STATIC_VERTEX } from './shaders'

const REACH = 128 // metres from the centre that the picture covers
const BACK = 260

export class SunShadow {
  readonly target: THREE.WebGLRenderTarget
  readonly view = new THREE.Matrix4() // world to 0..1 across and in depth
  readonly size: THREE.Vector3 // one texel, one metre, and the depth range in metres
  stale = true
  private camera = new THREE.OrthographicCamera(-REACH, REACH, REACH, -REACH, 0, BACK * 2)
  private scene = new THREE.Scene()
  private fixed: THREE.ShaderMaterial
  private seats: THREE.ShaderMaterial

  constructor(pixels: number) {
    const depth = new THREE.DepthTexture(pixels, pixels, THREE.UnsignedShortType)
    depth.minFilter = depth.magFilter = THREE.NearestFilter
    this.target = new THREE.WebGLRenderTarget(pixels, pixels, { depthTexture: depth, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, format: THREE.RedFormat, generateMipmaps: false })
    this.size = new THREE.Vector3(1 / pixels, 1 / (2 * REACH), BACK * 2)
    const make = (vertexShader: string) => new THREE.ShaderMaterial({ vertexShader, fragmentShader: SHADOW_FRAGMENT, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2, colorWrite: false })
    this.fixed = make(SHADOW_STATIC_VERTEX)
    this.seats = make(SHADOW_SEAT_VERTEX)
  }

  add(mesh: THREE.Mesh, seat: boolean) {
    const twin = new THREE.Mesh(mesh.geometry, seat ? this.seats : this.fixed)
    twin.matrixAutoUpdate = false
    twin.frustumCulled = false
    // Shown whenever the original is: near seats come and go
    twin.userData.of = mesh
    this.scene.add(twin)
  }

  draw(renderer: THREE.WebGLRenderer, sun: THREE.Vector3) {
    if (!this.stale) return
    this.stale = false
    const c = this.camera
    c.position.copy(sun).multiplyScalar(BACK).add(new THREE.Vector3(0, 20, 0))
    c.up.set(0, 1, 0)
    c.lookAt(0, 20, 0)
    c.updateMatrixWorld()
    this.view.makeScale(0.5, 0.5, 0.5).setPosition(0.5, 0.5, 0.5).multiply(c.projectionMatrix).multiply(c.matrixWorldInverse)
    for (const twin of this.scene.children) twin.visible = (twin.userData.of as THREE.Mesh).visible
    const before = renderer.getRenderTarget()
    renderer.setRenderTarget(this.target)
    renderer.clear()
    renderer.render(this.scene, c)
    renderer.setRenderTarget(before)
  }

  dispose() {
    this.target.depthTexture?.dispose()
    this.target.dispose()
    this.fixed.dispose()
    this.seats.dispose()
  }
}
