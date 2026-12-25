declare module 'n8ao' {
  import type { Pass } from 'postprocessing'
  import type { Camera, Color, Scene } from 'three'

  export class N8AOPostPass extends Pass {
    constructor(scene: Scene, camera: Camera, width?: number, height?: number)
    configuration: {
      aoSamples: number
      aoRadius: number
      denoiseSamples: number
      denoiseRadius: number
      distanceFalloff: number
      intensity: number
      color: Color
      halfRes: boolean
      gammaCorrection: boolean
      transparencyAware: boolean
      screenSpaceRadius: boolean
    }
    autoDetectTransparency: boolean
  }
}
