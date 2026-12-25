'use client'

import { memo, useMemo } from 'react'
import { curvePoint, type Section, type StadiumModel } from '@/lib/stadium/model'

const STEP = 15 // pixels between seats
const PAD = 20
const SPACING = 0.5 // metres between seats

const clamp = (v: number, limit: number) => Math.max(-limit, Math.min(limit, v))

type Props = { model: StadiumModel; section: Section; hot: number | null; chosen: number | null; onHover: (seat: number | null) => void; onPick: (seat: number) => void }

// The seats of one block with the pitch at the bottom, the same way round as the 3D view
function SeatMap({ model, section, hot, chosen, onHover, onPick }: Props) {
  const { seats, width, height } = useMemo(() => {
    const { row, position } = model.seats
    const { curve } = model
    // Every seat's place along its row, in seats to the right of the middle of the block. Rows of a
    // corner block are arcs round the same centre. Stairs and tunnels show up as gaps.
    const flat = (x: number, y: number) => {
      const cx = clamp(x, curve.a - curve.r)
      const cy = clamp(y, curve.b - curve.r)
      return [cx, cy, x - cx, y - cy]
    }
    const middle = curvePoint(curve, (section.t[0] + section.t[1]) / 2, section.d[0])
    const [mx, my, nx, ny] = flat(middle[0], middle[1])
    const long = Math.hypot(nx, ny)
    const across = (i: number) => {
      const [cx, cy, vx, vy] = flat(position[i * 3], -position[i * 3 + 2])
      const straight = ((cx - mx) * ny - (cy - my) * nx) / long
      const round = Math.atan2(vx * ny - vy * nx, vx * nx + vy * ny) * Math.hypot(vx, vy)
      return (straight + round) / SPACING
    }
    const all = Array.from({ length: section.count }, (_, k) => section.first + k)
    const at = all.map(across)
    const reach = Math.max(...at.map(Math.abs))
    const out = all.map((i, k) => ({ i, x: PAD + (reach + at[k]) * STEP, y: 8 + (section.rows - row[i]) * STEP }))
    return { seats: out, width: PAD * 2 + reach * 2 * STEP, height: 16 + (section.rows - 1) * STEP }
  }, [model, section])

  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden className="mx-auto block touch-pan-x touch-pan-y" onPointerLeave={() => onHover(null)}>
      {seats.map(({ i, x, y }) => (
        <rect
          key={i}
          x={x - 5.5}
          y={y - 5.5}
          width={11}
          height={11}
          rx={3}
          data-chosen={i === chosen || undefined}
          onClick={() => onPick(i)}
          onPointerEnter={e => e.pointerType === 'mouse' && onHover(i)}
          className={`cursor-pointer ${i === chosen ? 'fill-white' : i === hot ? 'fill-cyan-300' : 'fill-[#4668d8] hover:fill-cyan-300'}`}
        />
      ))}
    </svg>
  )
}

export default memo(SeatMap)
