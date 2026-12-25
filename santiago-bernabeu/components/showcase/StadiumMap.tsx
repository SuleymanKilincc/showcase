'use client'

import { memo, useMemo } from 'react'
import { curvePoint, type Section, type StadiumModel, type Stand } from '@/lib/stadium/model'

// The plan of the stadium. The upper rings hang over the lower ones, so here every ring gets a band
// of its own, further out than it really is. North is to the left, the east stand at the top.
const BAND = 11
const bandOf = (ring: number) => 4 + ring * BAND

const plan = (curve: StadiumModel['curve'], t: number, d: number) => {
  const [x, y] = curvePoint(curve, t, d)
  return `${x.toFixed(1)} ${(-y).toFixed(1)}`
}

function sectionPath(curve: StadiumModel['curve'], s: Section) {
  const d0 = bandOf(s.ring)
  const d1 = d0 + BAND - 1.6
  const pad = Math.min(0.5, (s.t[1] - s.t[0]) * 0.05)
  const [a, b] = [s.t[0] + pad, s.t[1] - pad]
  const steps = Math.max(2, Math.ceil((b - a) / 3))
  const ts = Array.from({ length: steps + 1 }, (_, i) => a + ((b - a) * i) / steps)
  return `M${ts.map(t => plan(curve, t, d0)).join('L')}L${ts.reverse().map(t => plan(curve, t, d1)).join('L')}Z`
}

const ALL = '-152 -134 304 254'
// One stand is turned so that the pitch is at the bottom, as in the 3D view
const VIEW: Record<Stand, { box: string; turn: number }> = {
  west: { box: '-84 -126 168 92', turn: 180 },
  east: { box: '-84 -134 168 100', turn: 0 },
  south: { box: '-93 -153 186 100', turn: -90 },
  north: { box: '-93 -153 186 100', turn: 90 },
}

type Props = {
  model: StadiumModel
  stand: Stand | null
  hotStand: Stand | null
  hotSector: number | null
  onStand: (stand: Stand) => void
  onSector: (id: number) => void
  onHoverStand: (stand: Stand | null) => void
  onHoverSector: (id: number | null) => void
}

function StadiumMap({ model, stand, hotStand, hotSector, onStand, onSector, onHoverStand, onHoverSector }: Props) {
  const shapes = useMemo(
    () =>
      model.sections.map(s => {
        const [x, y] = curvePoint(model.curve, (s.t[0] + s.t[1]) / 2, bandOf(s.ring) + (BAND - 1.6) / 2)
        return { s, path: sectionPath(model.curve, s), x, y: -y }
      }),
    [model],
  )
  const turn = stand ? VIEW[stand].turn : 0
  // The same places can be chosen from the lists beside the plan, so it stays out of the tab order
  return (
    <svg viewBox={stand ? VIEW[stand].box : ALL} aria-hidden className="block h-full w-full select-none" onPointerLeave={() => (stand ? onHoverSector(null) : onHoverStand(null))}>
      <g transform={`rotate(${turn})`}>
        <rect x={-52.5} y={-34} width={105} height={68} rx={1.5} className="fill-emerald-400/15 stroke-emerald-300/50" strokeWidth={0.8} />
        <path d="M0 -34V34" className="stroke-emerald-300/50" strokeWidth={0.6} />
        <circle r={9.15} fill="none" className="stroke-emerald-300/50" strokeWidth={0.6} />
        <path d="M-52.5 -20.2H-36V20.2H-52.5M52.5 -20.2H36V20.2H52.5" fill="none" className="stroke-emerald-300/50" strokeWidth={0.6} />
        {shapes.map(({ s, path, x, y }) => {
          const active = stand === null || s.stand === stand
          const hot = stand === null ? hotStand === s.stand : hotSector === s.id
          return (
            <g key={s.id}>
              <path
                d={path}
                onClick={() => (active && stand ? onSector(s.id) : onStand(s.stand))}
                onPointerEnter={e => {
                  if (e.pointerType !== 'mouse') return
                  if (stand === null) onHoverStand(s.stand)
                  else onHoverSector(active ? s.id : null)
                }}
                className={`cursor-pointer transition-[fill] duration-150 ${hot ? 'fill-cyan-300' : active ? 'fill-[#3b5fd0]' : 'fill-white/[0.07]'}`}
                fillOpacity={hot ? 1 : active ? 0.55 + s.ring * 0.05 : 1}
              />
              {stand && active && (
                <text transform={`translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${-turn})`} textAnchor="middle" dominantBaseline="central" fontSize={3.6} className={`font-geist-mono pointer-events-none ${hot ? 'fill-[#04222b]' : 'fill-white/90'}`}>
                  {s.n}
                </text>
              )}
            </g>
          )
        })}
      </g>
    </svg>
  )
}

export default memo(StadiumMap)

// A small plan with a dot for the seat and a cone for where the viewer looks. The page turns the
// cone through its id, so looking around does not re-render anything.
export function SeatCompass({ model, seat, coneRef }: { model: StadiumModel; seat: number; coneRef: (el: SVGGElement | null) => void }) {
  const { a, b, r, arc } = model.curve
  const loop = 4 * (a - r + (b - r) + arc) // once round the stadium
  const ring = (d: number) => `M${Array.from({ length: 120 }, (_, i) => plan(model.curve, (i / 120) * loop, d)).join('L')}Z`
  const { position } = model.seats
  const x = position[seat * 3]
  const y = position[seat * 3 + 2]
  return (
    <svg viewBox="-122 -104 244 208" aria-hidden className="block h-full w-full">
      <path d={`${ring(54)}${ring(0)}`} fillRule="evenodd" className="fill-white/10 stroke-white/20" strokeWidth={1} />
      <rect x={-52.5} y={-34} width={105} height={68} className="fill-emerald-400/20 stroke-emerald-300/50" strokeWidth={1} />
      <g transform={`translate(${x.toFixed(1)} ${y.toFixed(1)})`}>
        <g ref={coneRef}>
          <path d="M0 0L64 -36A73 73 0 0 1 64 36Z" className="fill-cyan-300/30" />
        </g>
        <circle r={6} className="fill-cyan-300 stroke-page" strokeWidth={2} />
      </g>
    </svg>
  )
}
