'use client'

import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useLanguage } from '@/contexts/LanguageContext'
import { TIMES, WEATHERS, type Moment, type Time, type Weather } from '@/lib/stadium/moments'

const icon = { width: 18, height: 18, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true } as const
const CLOUD = 'M7 18a4 4 0 0 1-.4-8 5.5 5.5 0 0 1 10.6-1.2A4.6 4.6 0 0 1 17 18z'

const TIME_ICONS: Record<Time, ReactNode> = {
  morning: <><path d="M3 19h18M6.5 15a5.5 5.5 0 0 1 11 0M12 3v4M9.8 5.2 12 3l2.2 2.2M4 10l1.6 1.2M20 10l-1.6 1.2" /></>,
  noon: <><circle cx="12" cy="12" r="4.2" /><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M18.7 5.3l-1.6 1.6M6.9 17.1l-1.6 1.6" /></>,
  golden: <><path d="M3 16h18M6 19.5h12M6.5 16a5.5 5.5 0 0 1 11 0M12 4.5v2.4M4.6 8.6l1.7 1.5M19.4 8.6l-1.7 1.5" /></>,
  dusk: <><path d="M3 18h18M8 21h8M16.5 13.6A5.6 5.6 0 0 1 9.6 5a6 6 0 1 0 6.9 8.6z" /></>,
  night: <><path d="M19.5 14.5A8 8 0 0 1 9.5 4.5a8 8 0 1 0 10 10z" /><path d="M16.5 4v3M15 5.5h3" /></>,
}
const WEATHER_ICONS: Record<Weather, ReactNode> = {
  clear: <><circle cx="12" cy="12" r="5" /><circle cx="12" cy="12" r="8.6" strokeDasharray="0.1 4.4" /></>,
  cloudy: <><path d="M15.8 7.6A4 4 0 0 0 8.4 6.2" /><path d="M12 1.8v.8M5.6 4.4l.6.6M18.4 4.4l-.6.6" /><path d={CLOUD} transform="translate(0 2.4)" /></>,
  overcast: <path d={CLOUD} transform="translate(0 -1)" />,
  rain: <><path d={CLOUD} transform="translate(0 -4)" /><path d="M8.5 17.5l-1 3M12.5 17.5l-1 3M16.5 17.5l-1 3" /></>,
  fog: <path d="M4 7h13M7 11h13M4 15h13M8 19h9" />,
}

type Props = { moment: Moment; busy: boolean; onChange: (m: Moment) => void }

function Row<T extends string>({ label, names, icons, all, value, onPick }: { label: string; names: Record<string, string>; icons: Record<T, ReactNode>; all: readonly T[]; value: T; onPick: (v: T) => void }) {
  return (
    <div role="group" aria-label={label} className="flex gap-0.5">
      {all.map(v => (
        <button
          key={v}
          type="button"
          onClick={() => onPick(v)}
          aria-label={names[v]}
          title={names[v]}
          aria-pressed={v === value}
          className={`flex h-9 w-10 items-center justify-center rounded-lg transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300/60 ${v === value ? 'bg-cyan-300 text-[#04222b]' : 'text-zinc-300 hover:bg-white/10 hover:text-zinc-50'}`}
        >
          <svg {...icon}>{icons[v]}</svg>
        </button>
      ))}
    </div>
  )
}

export default function MomentPicker({ moment, busy, onChange }: Props) {
  const { t } = useLanguage()
  const m = t.showcase.moment
  return (
    <div>
      <p className="flex items-center justify-between gap-2 px-2 pb-1 pt-1 text-xs text-zinc-300" role="status">
        <span>{`${m.times[moment.time]} · ${m.weathers[moment.weather]}`}</span>
        {busy && <span aria-hidden className="h-3 w-3 animate-spin rounded-full border-2 border-cyan-300 border-t-transparent" />}
      </p>
      <Row label={m.time} names={m.times} icons={TIME_ICONS} all={TIMES} value={moment.time} onPick={time => onChange({ ...moment, time })} />
      <Row label={m.weather} names={m.weathers} icons={WEATHER_ICONS} all={WEATHERS} value={moment.weather} onPick={weather => onChange({ ...moment, weather })} />
    </div>
  )
}

// On phones the choice hides behind one button in the bar at the top
export function MomentButton({ card, ...props }: Props & { card: string }) {
  const { t } = useLanguage()
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const away = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !box.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', away)
    document.addEventListener('keydown', away)
    return () => {
      document.removeEventListener('pointerdown', away)
      document.removeEventListener('keydown', away)
    }
  }, [open])
  return (
    <div ref={box}>
      <button type="button" onClick={() => setOpen(o => !o)} aria-expanded={open} aria-label={t.showcase.moment.open} className="flex items-center gap-1 rounded-lg px-2 py-1.5 text-zinc-300 hover:bg-white/10">
        <svg {...icon} width={16} height={16}>{TIME_ICONS[props.moment.time]}</svg>
        <svg {...icon} width={16} height={16}>{WEATHER_ICONS[props.moment.weather]}</svg>
      </button>
      {open && (
        <div className={`${card} absolute left-0 top-full z-10 mt-2 rounded-xl p-1`}>
          <MomentPicker {...props} />
        </div>
      )}
    </div>
  )
}
