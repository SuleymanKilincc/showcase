// The time of day and the weather: which stored lights to mix, where the sun stands and what hangs
// in the air. The names of lights and skies are those of scripts/stadium/looks.py.

export const TIMES = ['morning', 'noon', 'golden', 'dusk', 'night'] as const
export const WEATHERS = ['clear', 'cloudy', 'overcast', 'rain', 'fog'] as const
export type Time = (typeof TIMES)[number]
export type Weather = (typeof WEATHERS)[number]
export type Moment = { time: Time; weather: Weather }
export type LightName = 'lamps' | 'morning' | 'noon' | 'golden' | 'dusk' | 'overcast'
type Colour = [number, number, number]

export const DEFAULT_MOMENT: Moment = { time: 'dusk', weather: 'clear' }

export type Look = {
  lights: { name: LightName; tint: Colour }[]
  lamps: number // strength of the stadium's own lamps against full power
  sun: { from: 'morning' | 'noon' | 'golden'; share: number } | null
  sky: { name: string; tint: Colour; blur: number } // blur: the level of detail the camera sees it at
  exposure: number
  led: number // brightness of the screens
  haze: { colour: Colour; density: number } // light that a long way through the air takes on, per metre
  air: number // scattering per metre for the light shafts
  wet: number
  rain: number
}

const grey = (v: number): Colour => [v, v, v]
const times = (c: Colour, k: number): Colour => [c[0] * k, c[1] * k, c[2] * k]

// Lamps: the floodlights stay on by day, as they do for television, but the sun drowns them
const BASE: Record<Time, { lamps: number; exposure: number; led: number; haze: Colour; ceiling: Colour }> = {
  morning: { lamps: 0.22, exposure: 1.3, led: 0.85, haze: [0.42, 0.52, 0.66], ceiling: [0.72, 0.77, 0.84] },
  noon: { lamps: 0.2, exposure: 1.28, led: 0.9, haze: [0.46, 0.55, 0.68], ceiling: [0.85, 0.88, 0.93] },
  golden: { lamps: 0.42, exposure: 1.4, led: 0.8, haze: [0.5, 0.38, 0.26], ceiling: [0.42, 0.4, 0.42] },
  dusk: { lamps: 1, exposure: 1.18, led: 1, haze: [0.105, 0.125, 0.17], ceiling: [0.075, 0.095, 0.165] },
  night: { lamps: 1, exposure: 1.18, led: 1, haze: [0.075, 0.08, 0.1], ceiling: [0.03, 0.027, 0.03] },
}

export function lookOf({ time, weather }: Moment): Look {
  const b = BASE[time]
  const day = time === 'morning' || time === 'noon' || time === 'golden'
  const open = weather === 'clear' || weather === 'cloudy'
  const lights: Look['lights'] = []
  let { lamps, exposure } = b
  if (open) {
    const share = weather === 'cloudy' ? 0.85 : 1
    if (time !== 'night') lights.push({ name: time, tint: grey(share) })
    else lights.push({ name: 'overcast', tint: [0.006, 0.008, 0.014] })
    if (weather === 'cloudy' && time !== 'night') lights.push({ name: 'overcast', tint: times(b.ceiling, 0.3) })
  } else {
    // Without the sun the camera opens up, and the lamps count for more
    if (day) {
      lamps = Math.max(lamps, 0.55)
      exposure = 1.3
    }
    lights.push({ name: 'overcast', tint: times(b.ceiling, weather === 'rain' ? 0.62 : 1) })
  }
  lights.unshift({ name: 'lamps', tint: grey(lamps) })
  const thick = { clear: 1, cloudy: 1.1, overcast: 0.8, rain: 1.6, fog: 14 }[weather]
  const veil: Colour = open ? b.haze : day ? times(b.ceiling, 0.62) : times(b.haze, weather === 'fog' ? 2.1 : 1.1)
  return {
    lights,
    lamps,
    sun: open && day ? { from: time, share: weather === 'cloudy' ? 0.94 : 1 } : null,
    sky: open
      ? { name: `${time}-${weather}`, tint: grey(1), blur: 0 }
      : { name: 'overcast', tint: times(b.ceiling, weather === 'rain' ? 0.6 : 1), blur: weather === 'fog' ? 5 : 0 },
    exposure,
    led: b.led,
    haze: { colour: veil, density: (open ? (day ? 0.00018 : 0.0004) : 0.00085) * thick },
    air: (day && open ? 0.0002 : 0.00022) * thick,
    wet: weather === 'rain' ? 1 : 0,
    rain: weather === 'rain' ? 1 : 0,
  }
}

export function parseMoment(time: string | null, weather: string | null): Moment | null {
  const t = TIMES.find(x => x === time)
  const w = WEATHERS.find(x => x === weather)
  return t || w ? { time: t ?? DEFAULT_MOMENT.time, weather: w ?? DEFAULT_MOMENT.weather } : null
}
