'use client'

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useLanguage } from '@/contexts/LanguageContext'
import type { Quality, StadiumEngine } from '@/lib/stadium/engine'
import { findSeat, loadModel, seatAt, type Section, type StadiumModel, type Stand } from '@/lib/stadium/model'
import { DEFAULT_MOMENT, parseMoment, type Moment } from '@/lib/stadium/moments'
import { hasWebGL2, pickQuality, rememberQuality } from '@/lib/stadium/quality'
import MomentPicker, { MomentButton } from './MomentPicker'
import StadiumAbout from './StadiumAbout'
import StadiumMap, { SeatCompass } from './StadiumMap'
import SeatMap from './SeatMap'

const QUALITIES: Quality[] = ['low', 'high', 'ultra', 'extreme']
// After a driver reset: start again with less
const CALMER: Record<Quality, Quality> = { extreme: 'ultra', ultra: 'high', high: 'high', low: 'low' }
const STANDS: Stand[] = ['west', 'east', 'north', 'south']
// Block, row and seat of the shortcuts on the first screen
const QUICK = { halfway: [301, 4, 4], goal: [118, 9, 6], corner: [310, 5, 14], top: [708, 6, 12] } as const

const fill = (text: string, values: Record<string, string | number>) => text.replace(/\{(\w+)\}/g, (_, k) => String(values[k] ?? ''))

const THIN_SCROLLBAR = '[scrollbar-color:rgba(255,255,255,0.22)_transparent] [scrollbar-width:thin]'

// The middle of a block, as the first suggestion
function middleSeat(model: StadiumModel, section: Section) {
  const { row, number } = model.seats
  const inRow: number[] = []
  for (let i = section.first; i < section.first + section.count; i++) if (row[i] === Math.ceil(section.rows / 2)) inRow.push(i)
  inRow.sort((a, b) => number[a] - number[b])
  return inRow[inRow.length >> 1] ?? section.first
}

type Place = { stand: Stand | null; sector: number | null; seat: number | null }
const START: Place = { stand: null, sector: null, seat: null }

const icon = { width: 18, height: 18, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true } as const

function ToolButton({ label, onClick, children, pressed }: { label: string; onClick: () => void; children: ReactNode; pressed?: boolean }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={label}
      title={label}
      aria-pressed={pressed}
      className="flex h-10 w-10 items-center justify-center rounded-lg text-zinc-300 transition-colors hover:bg-white/10 hover:text-zinc-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300/60"
    >
      {children}
    </button>
  )
}

export default function StadiumShowcase() {
  const { t, language } = useLanguage()
  const ui = t.showcase.ui
  const n = useMemo(() => new Intl.NumberFormat(language), [language])

  const [model, setModel] = useState<StadiumModel | null>(null)
  const [engine, setEngine] = useState<StadiumEngine | null>(null)
  const [quality, setQuality] = useState<Quality | null>(null)
  const [progress, setProgress] = useState(0)
  const [problem, setProblem] = useState<'webgl' | 'load' | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [place, setPlace] = useState<Place>(START)
  const [hotStand, setHotStand] = useState<Stand | null>(null)
  const [hotSector, setHotSector] = useState<number | null>(null)
  const [hotSeat, setHotSeat] = useState<number | null>(null)
  const [chosen, setChosen] = useState(0) // the seat that 'Sit here' would take
  const [arrived, setArrived] = useState(false)
  const [touched, setTouched] = useState(false)
  const [traced, setTraced] = useState<number | null>(null)
  const [copied, setCopied] = useState(false)
  const [full, setFull] = useState(false)
  const [canFull, setCanFull] = useState(false)
  const [coarse, setCoarse] = useState(false)
  const [about, setAbout] = useState(false)
  const [moment, setMoment] = useState<Moment>(DEFAULT_MOMENT)
  const [shown, setShown] = useState<Moment | null>(null) // the light the engine shows now

  const root = useRef<HTMLDivElement>(null)
  const stage = useRef<HTMLDivElement>(null)
  const panel = useRef<HTMLDivElement>(null)
  const cone = useRef<SVGGElement | null>(null)
  const yaw = useRef(0)
  const opened = useRef(false)
  const losses = useRef(0)
  const seatCard = useRef<HTMLDivElement>(null)
  const momentNow = useRef(moment)
  momentNow.current = moment

  const turnCone = useCallback((angle: number) => {
    yaw.current = angle
    cone.current?.setAttribute('transform', `rotate(${((-angle * 180) / Math.PI).toFixed(1)})`)
  }, [])
  const setCone = useCallback(
    (el: SVGGElement | null) => {
      cone.current = el
      turnCone(yaw.current)
    },
    [turnCone],
  )

  // ---- loading

  useEffect(() => {
    setCoarse(window.matchMedia('(pointer: coarse)').matches)
    setCanFull(Boolean(document.fullscreenEnabled))
    if (!hasWebGL2() || typeof DecompressionStream === 'undefined') {
      setProblem('webgl')
      return
    }
    setQuality(q => q ?? pickQuality())
    let gone = false
    setProblem(null)
    loadModel(share => !gone && setProgress(share * 0.7))
      .then(m => {
        if (gone) return
        // A shared link opens straight in its seat
        const query = new URLSearchParams(window.location.search)
        const wanted = query.get('seat')?.split('-').map(Number)
        const when = parseMoment(query.get('time'), query.get('weather'))
        if (when && !opened.current) setMoment(when)
        if (wanted?.length === 3 && !opened.current) {
          const seat = findSeat(m, wanted[0], wanted[1], wanted[2])
          if (seat >= 0) {
            const { section } = seatAt(m, seat)
            setPlace({ stand: section.stand, sector: section.id, seat })
          }
        }
        opened.current = true
        setModel(m)
      })
      .catch(() => !gone && setProblem('load'))
    return () => {
      gone = true
    }
  }, [attempt])

  const choose = useRef({ stand: (_: Stand) => {}, sector: (_: number) => {}, seat: (_: number) => {} })

  useEffect(() => {
    if (!model || !quality || !stage.current) return
    let gone = false
    let made: StadiumEngine | null = null
    const first = momentNow.current
    setTraced(null)
    setShown(null)
    import('@/lib/stadium/engine')
      .then(({ StadiumEngine }) =>
        StadiumEngine.create(stage.current!, model, quality, {
          font: getComputedStyle(document.body).getPropertyValue('--font-geist') || 'sans-serif',
          reducedMotion: window.matchMedia('(prefers-reduced-motion: reduce)').matches,
          moment: first,
          events: {
            hoverStand: setHotStand,
            hoverSection: setHotSector,
            hoverSeat: setHotSeat,
            pickStand: s => choose.current.stand(s),
            pickSection: id => choose.current.sector(id),
            pickSeat: i => choose.current.seat(i),
            arrive: () => setArrived(true),
            look: turnCone,
            lost: () => {
              if (losses.current++ > 2) return setProblem('load')
              setQuality(q => q && CALMER[q])
              setAttempt(a => a + 1)
            },
            trace: share => setTraced(share === null ? null : Math.floor(share * 100)),
          },
        }),
      )
      .then(e => {
        if (gone) return e.dispose()
        made = e
        setProgress(1)
        setShown(first)
        setEngine(e)
        // For checks and for taking the poster (scripts/stadium/README.md)
        if (process.env.NODE_ENV === 'development') Object.assign(window, { stadium: e })
      })
      .catch(() => !gone && setProblem('load'))
    return () => {
      gone = true
      made?.dispose()
      setEngine(null)
    }
  }, [model, quality, turnCone, attempt])

  // The old light stays until the new one has loaded
  useEffect(() => {
    if (!engine || !shown || (shown.time === moment.time && shown.weather === moment.weather)) return
    let gone = false
    engine.setMoment(moment).then(
      done => done && !gone && setShown(moment),
      () => !gone && setMoment(shown),
    )
    return () => {
      gone = true
    }
  }, [engine, moment, shown])
  const changing = Boolean(shown) && (shown!.time !== moment.time || shown!.weather !== moment.weather)

  // ---- what the engine shows

  const section = model && place.sector !== null ? model.sections[place.sector] : null
  const view = useMemo(() => (model && place.seat !== null ? seatAt(model, place.seat) : null), [model, place.seat])
  const step = view ? 3 : section ? 2 : place.stand ? 1 : 0

  useEffect(() => {
    if (!engine) return
    engine.canvas.setAttribute('aria-label', ui.canvas)
    engine.canvas.setAttribute('role', 'application')
  }, [engine, ui.canvas])

  useEffect(() => {
    if (!engine) return
    const up = (s: string) => s.toLocaleUpperCase(language)
    engine.setText({
      venue: 'SANTIAGO BERNABÉU',
      seat: view ? [up(fill(ui.sector, { n: view.section.n })), up(`${ui.row} ${view.row} · ${ui.seat} ${view.number}`)] : [],
      words: { home: 'LOCAL', away: 'VISITANTE', ...t.showcase.screen },
      ads: ['SULEYMANKILINC.COM', 'PERFHUB', 'HALCYON', 'PAPER LANTERN'],
    })
  }, [engine, view, ui, language, t.showcase.screen])

  // The panel hides part of the picture while choosing
  useEffect(() => {
    if (!engine || !panel.current) return
    const measure = () => {
      const p = panel.current?.getBoundingClientRect()
      const s = stage.current?.getBoundingClientRect()
      if (!p || !s) return
      if (p.width > s.width * 0.7) engine.setInset(0, Math.round(s.bottom - p.top))
      else engine.setInset(Math.round(s.right - p.left), 0)
    }
    measure()
    const watch = new ResizeObserver(measure)
    watch.observe(panel.current)
    return () => watch.disconnect()
  }, [engine, step === 3]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!engine) return
    if (place.seat !== null) {
      setArrived(false)
      engine.enterSeat(place.seat)
    } else if (place.sector !== null) engine.showSeats(place.sector)
    else if (place.stand) engine.showSectors(place.stand)
    else engine.showStands()
  }, [engine, place])

  // The pressed button is gone after each step: hand the keyboard focus on instead of dropping it
  useEffect(() => {
    if (engine && document.activeElement === document.body) (panel.current ?? seatCard.current)?.focus({ preventScroll: true })
  }, [step]) // eslint-disable-line react-hooks/exhaustive-deps

  // The chosen seat stays lit in the 3D view while no other one is pointed at
  useEffect(() => {
    if (engine && step === 2) engine.hotSeat(hotSeat ?? chosen)
  }, [engine, step, place, hotSeat, chosen])

  // The address bar always holds a link to this seat and this light
  useEffect(() => {
    if (!model) return
    const url = new URL(window.location.href)
    if (view) url.searchParams.set('seat', `${view.section.n}-${view.row}-${view.number}`)
    else url.searchParams.delete('seat')
    for (const k of ['time', 'weather'] as const) {
      if (moment[k] === DEFAULT_MOMENT[k]) url.searchParams.delete(k)
      else url.searchParams.set(k, moment[k])
    }
    window.history.replaceState(window.history.state, '', url)
  }, [model, view, moment])

  useEffect(() => {
    const change = () => setFull(document.fullscreenElement === root.current)
    document.addEventListener('fullscreenchange', change)
    return () => document.removeEventListener('fullscreenchange', change)
  }, [])

  // ---- choosing

  const clearHot = () => {
    setHotStand(null)
    setHotSector(null)
    setHotSeat(null)
  }
  const goStand = useCallback((stand: Stand | null) => {
    clearHot()
    setPlace({ stand, sector: null, seat: null })
  }, [])
  const goSector = useCallback(
    (id: number, from?: number) => {
      if (!model) return
      clearHot()
      setChosen(from ?? middleSeat(model, model.sections[id]))
      setPlace({ stand: model.sections[id].stand, sector: id, seat: null })
    },
    [model],
  )
  const goSeat = useCallback(
    (seat: number) => {
      if (!model) return
      clearHot()
      const { section } = seatAt(model, seat)
      setPlace({ stand: section.stand, sector: section.id, seat })
    },
    [model],
  )
  choose.current = { stand: goStand, sector: goSector, seat: goSeat }

  const hoverStand = useCallback((s: Stand | null) => (setHotStand(s), engine?.hotStand(s)), [engine])
  const hoverSector = useCallback((id: number | null) => (setHotSector(id), engine?.hotSection(id)), [engine])

  const changeQuality = (q: Quality) => {
    rememberQuality(q)
    setQuality(q)
  }

  const share = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {}
  }

  const toggleFull = () => {
    if (document.fullscreenElement) document.exitFullscreen()
    else root.current?.requestFullscreen().catch(() => {})
  }

  // ---- text for the thing under the pointer

  const tip = (() => {
    if (!model || step === 3) return null
    if (step === 0) return hotStand ? ui.stands[hotStand] : null
    if (step === 1 && hotSector !== null) {
      const s = model.sections[hotSector]
      return `${fill(ui.sector, { n: s.n })} · ${ui.levels[s.ring]} · ${fill(ui.seats, { n: n.format(s.count) })}`
    }
    if (step === 2 && hotSeat !== null) return fill(ui.place, { row: model.seats.row[hotSeat], seat: model.seats.number[hotSeat] })
    return null
  })()

  const card = 'rounded-2xl border border-white/10 bg-[#0b0d14]/85 shadow-2xl shadow-black/50 backdrop-blur-xl'

  return (
    <div ref={root} className="theme-dark font-geist relative h-[100svh] min-h-[20rem] overflow-hidden bg-[#0a0d18] text-zinc-200">
      <div ref={stage} className={`absolute inset-0 transition-opacity duration-700 ${engine ? 'opacity-100' : 'opacity-0'}`} onPointerDown={() => setTouched(true)} />
      <div aria-hidden className="pointer-events-none absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-black/80 via-black/40 to-transparent" />

      <h1 className="sr-only">{`${t.showcase.stadium.name}: ${t.showcase.stadium.tag}`}</h1>

      {!engine && !problem && (
        <div role="status" className="absolute inset-0 flex flex-col items-center justify-center gap-4">
          <p className="text-sm text-zinc-300">{ui.loading}…</p>
          <div className="h-1 w-52 overflow-hidden rounded-full bg-white/10">
            <div className="h-full rounded-full bg-cyan-300 transition-[width] duration-300" style={{ width: `${Math.max(4, Math.round((model ? 0.85 : progress) * 100))}%` }} />
          </div>
        </div>
      )}
      {problem && (
        <div role="alert" className="absolute inset-0 flex flex-col items-center justify-center gap-4 px-6 text-center">
          <p className="max-w-sm text-sm leading-relaxed text-zinc-300">{problem === 'webgl' ? ui.noWebgl : ui.failed}</p>
          {problem === 'load' && (
            <button type="button" onClick={() => setAttempt(a => a + 1)} className="rounded-lg bg-zinc-50 px-4 py-2 text-sm font-medium text-zinc-950 hover:bg-cyan-100">
              {ui.retry}
            </button>
          )}
        </div>
      )}

      {engine && tip && (
        <p className="pointer-events-none absolute left-1/2 top-32 -translate-x-1/2 sm:top-20 whitespace-nowrap rounded-full border border-white/10 bg-[#0b0d14]/85 px-4 py-1.5 text-sm text-zinc-100 backdrop-blur side:left-[calc((100%-min(25rem,45vw))/2)]">{tip}</p>
      )}

      {/* Tools: graphics, zoom, full screen, about */}
      {model && (
        <div className="absolute left-3 top-[4.25rem] flex flex-col items-start gap-2 sm:left-5 sm:top-20">
          <div role="group" aria-label={ui.quality} className={`${card} relative z-10 flex items-center gap-0.5 rounded-xl p-1`}>
            {QUALITIES.map(q => (
              <button
                key={q}
                type="button"
                onClick={() => changeQuality(q)}
                aria-pressed={quality === q}
                title={ui.qualityNotes[q]}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300/60 ${
                  quality === q ? 'bg-cyan-300 text-[#04222b]' : 'text-zinc-300 hover:bg-white/10 hover:text-zinc-50'
                }`}
              >
                {ui.qualities[q]}
              </button>
            ))}
            <div className="sm:hidden short:!block">
              <MomentButton card={card} moment={moment} busy={changing} onChange={setMoment} />
            </div>
            <button type="button" onClick={() => setAbout(true)} aria-label={ui.about} className="rounded-lg px-2 py-1.5 text-zinc-300 hover:bg-white/10 sm:hidden">
              <svg {...icon} width={16} height={16}><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></svg>
            </button>
          </div>
          <div className={`${card} hidden rounded-xl p-1 sm:block short:!hidden`}>
            <MomentPicker moment={moment} busy={changing} onChange={setMoment} />
          </div>
          <div className={`${card} hidden flex-col rounded-xl p-1 sm:flex`}>
            <ToolButton label={ui.zoomIn} onClick={() => engine?.zoom(1)}>
              <svg {...icon}><path d="M12 5v14M5 12h14" /></svg>
            </ToolButton>
            <ToolButton label={ui.zoomOut} onClick={() => engine?.zoom(-1)}>
              <svg {...icon}><path d="M5 12h14" /></svg>
            </ToolButton>
            {canFull && (
              <ToolButton label={full ? ui.exitFullscreen : ui.fullscreen} onClick={toggleFull} pressed={full}>
                <svg {...icon}>{full ? <path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5" /> : <path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" />}</svg>
              </ToolButton>
            )}
            <ToolButton label={ui.about} onClick={() => setAbout(true)}>
              <svg {...icon}><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></svg>
            </ToolButton>
          </div>
          {(quality === 'ultra' || quality === 'extreme') && engine && step === 3 && (
            <p className={`${card} font-geist-mono rounded-lg px-3 py-1.5 text-[0.6875rem] text-zinc-300`}>
              {!engine.traces ? ui.noTrace : traced !== null && traced >= 100 ? ui.traced : !traced && quality === 'extreme' ? ui.tracingLive : fill(ui.tracing, { n: traced ?? 0 })}
            </p>
          )}
        </div>
      )}

      {/* The picker: a panel on the right, a sheet at the bottom on phones */}
      {model && step < 3 && (
        <div
          ref={panel}
          role="region"
          tabIndex={-1}
          aria-label={ui.panel}
          className={`${card} absolute inset-x-2 outline-none bottom-2 flex max-h-[48svh] flex-col overflow-hidden side:inset-x-auto side:bottom-5 side:right-5 side:top-20 side:max-h-none side:w-[min(25rem,45vw)] short:bottom-2 short:right-2 short:top-[4.25rem]`}
        >
          <div className="flex items-center gap-1 border-b border-white/[0.08] px-3 py-2">
            <ol aria-label={ui.stepsLabel} className="flex min-w-0 flex-1 items-center gap-1 text-sm">
              {[place.stand ? ui.stands[place.stand] : ui.steps[0], section ? fill(ui.sector, { n: section.n }) : ui.steps[1], ui.steps[2]].map((label, i) => (
                <li key={i} className="flex min-w-0 items-center gap-1">
                  {i > 0 && <span aria-hidden className="text-zinc-600">›</span>}
                  <button
                    type="button"
                    disabled={i >= step}
                    aria-current={i === step ? 'step' : undefined}
                    onClick={() => (i === 0 ? goStand(null) : goStand(place.stand))}
                    className={`truncate rounded-md px-2 py-1.5 transition-colors ${i === step ? 'font-medium text-cyan-200' : i < step ? 'text-zinc-200 hover:bg-white/10' : 'text-zinc-500'}`}
                  >
                    {label}
                  </button>
                </li>
              ))}
            </ol>
          </div>

          {step === 0 && <StandStep {...{ model, hotStand, hoverStand, goStand, goSector, hoverSector, hotSector, n, language }} onQuick={([a, b, c]) => {
            const seat = findSeat(model, a, b, c)
            if (seat >= 0) goSeat(seat)
          }} />}
          {step === 1 && place.stand && <SectorStep {...{ model, hotStand, hoverStand, goStand, goSector, hoverSector, hotSector }} stand={place.stand} />}
          {step === 2 && section && <SeatStep key={section.id} {...{ model, section, hotSeat, chosen, setChosen, goSeat }} hoverSeat={setHotSeat} />}
        </div>
      )}

      {/* Sitting down */}
      {model && view && (
        <div className={`absolute inset-x-2 bottom-2 transition-opacity duration-500 sm:inset-x-auto sm:bottom-5 sm:left-5 short:!bottom-2 short:!left-auto short:!right-2 ${arrived ? 'opacity-100' : 'pointer-events-none opacity-0'}`}>
          {!touched && <p className="mb-3 text-center text-sm text-zinc-100 [text-shadow:0_1px_6px_#000] sm:text-left">{coarse ? ui.hintTouch : ui.hint}</p>}
          <div ref={seatCard} tabIndex={-1} className={`${card} flex items-stretch gap-4 p-3 outline-none sm:p-4`}>
            <div className="hidden w-36 shrink-0 sm:block short:!hidden">
              <SeatCompass model={model} seat={view.index} coneRef={setCone} />
            </div>
            <div className="min-w-0 flex-1">
              <p className="text-base font-semibold text-zinc-50">{`${fill(ui.sector, { n: view.section.n })} · ${fill(ui.place, { row: view.row, seat: view.number })}`}</p>
              <p className="mt-0.5 text-sm text-zinc-400">{`${ui.stands[view.section.stand]} · ${ui.levels[view.section.ring]}`}</p>
              <dl className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-xs">
                {([['centre', view.toCentre], ['line', view.toPitch], ['height', view.height]] as const).map(([k, v]) => (
                  <div key={k}>
                    <dt className="text-zinc-400">{ui.facts[k]}</dt>
                    <dd className="font-geist-mono mt-0.5 text-sm text-zinc-100">{fill(ui.metres, { n: n.format(Math.round(v)) })}</dd>
                  </div>
                ))}
              </dl>
              <div className="mt-3 flex gap-2">
                <button type="button" onClick={() => goSector(view.section.id, view.index)} className="flex-1 whitespace-nowrap rounded-lg bg-zinc-50 px-3 py-2 text-sm font-medium text-zinc-950 transition-colors hover:bg-cyan-100">
                  {ui.change}
                </button>
                <button type="button" onClick={() => engine?.resetView()} className="flex-1 whitespace-nowrap rounded-lg border border-white/15 px-3 py-2 text-sm text-zinc-200 transition-colors hover:border-white/35">
                  {ui.reset}
                </button>
                <button type="button" onClick={share} aria-label={ui.share} title={ui.share} className="flex shrink-0 items-center rounded-lg border border-white/15 px-3 py-2 text-zinc-200 transition-colors hover:border-white/35">
                  <svg {...icon}>{copied ? <path d="M5 12.5l4.5 4.5L19 7.5" /> : <path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1.2 1.2M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1.2-1.2" />}</svg>
                </button>
                <span role="status" className="sr-only">{copied ? ui.copied : ''}</span>
              </div>
            </div>
          </div>
        </div>
      )}

      <StadiumAbout open={about} onClose={() => setAbout(false)} />
    </div>
  )
}

type PickProps = {
  model: StadiumModel
  hotStand: Stand | null
  hotSector: number | null
  hoverStand: (s: Stand | null) => void
  hoverSector: (id: number | null) => void
  goStand: (s: Stand) => void
  goSector: (id: number) => void
}

function StepTitle({ children, hint }: { children: ReactNode; hint?: string }) {
  return (
    <div className="px-4 pt-3">
      <h2 className="text-lg font-semibold tracking-tight text-zinc-50">{children}</h2>
      {hint && <p className="mt-0.5 hidden text-sm text-zinc-400 lg:block">{hint}</p>}
    </div>
  )
}

function StandStep({ model, hotStand, hotSector, hoverStand, hoverSector, goStand, goSector, onQuick, n }: PickProps & { n: Intl.NumberFormat; onQuick: (seat: readonly [number, number, number]) => void }) {
  const { t } = useLanguage()
  const ui = t.showcase.ui
  const counts = useMemo(() => {
    const out: Record<string, number> = {}
    for (const s of model.sections) out[s.stand] = (out[s.stand] ?? 0) + s.count
    return out
  }, [model])
  return (
    <div className={`flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain ${THIN_SCROLLBAR}`}>
      <StepTitle hint={ui.pickStandHint}>{ui.pickStand}</StepTitle>
      <div className="hidden h-[31svh] shrink-0 px-4 pt-3 lg:block">
        <StadiumMap model={model} stand={null} hotStand={hotStand} hotSector={hotSector} onStand={goStand} onSector={goSector} onHoverStand={hoverStand} onHoverSector={hoverSector} />
      </div>
      <ul className="grid grid-cols-2 gap-2 p-3 lg:p-4">
        {STANDS.map(s => (
          <li key={s}>
            <button
              type="button"
              onClick={() => goStand(s)}
              onPointerEnter={e => e.pointerType === 'mouse' && hoverStand(s)}
              onPointerLeave={e => e.pointerType === 'mouse' && hoverStand(null)}
              onFocus={() => hoverStand(s)}
              onBlur={() => hoverStand(null)}
              className={`h-full w-full rounded-xl border p-3 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300/60 ${hotStand === s ? 'border-cyan-300/60 bg-cyan-300/10' : 'border-white/10 bg-white/[0.03]'}`}
            >
              <span className="block text-sm font-medium text-zinc-50">{ui.stands[s]}</span>
              <span className="mt-0.5 block text-xs leading-snug text-zinc-400">{ui.standNotes[s]}</span>
              <span className="font-geist-mono mt-1.5 block text-[0.6875rem] text-zinc-400">{fill(ui.seats, { n: n.format(counts[s]) })}</span>
            </button>
          </li>
        ))}
      </ul>
      <div className="px-4 pb-4">
        <p className="text-xs text-zinc-400">{ui.quick}</p>
        <div className="mt-2 flex flex-wrap gap-2">
          {(Object.keys(QUICK) as (keyof typeof QUICK)[]).map(k => (
            <button key={k} type="button" onClick={() => onQuick(QUICK[k])} className="rounded-full border border-white/15 px-3 py-1.5 text-xs text-zinc-200 transition-colors hover:border-cyan-300/60 hover:text-cyan-100">
              {ui.quickSeats[k]}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

function SectorStep({ model, stand, hotStand, hotSector, hoverStand, hoverSector, goStand, goSector }: PickProps & { stand: Stand }) {
  const { t } = useLanguage()
  const ui = t.showcase.ui
  // Blocks by level, each level in the order they stand
  const levels = useMemo(() => {
    const by = new Map<number, Section[]>()
    for (const s of model.sections) {
      if (s.stand !== stand) continue
      if (!by.has(s.ring)) by.set(s.ring, [])
      by.get(s.ring)!.push(s)
    }
    return Array.from(by.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([ring, list]) => ({ ring, list: list.sort((a, b) => a.n - b.n) }))
  }, [model, stand])
  return (
    <div className={`flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain ${THIN_SCROLLBAR}`}>
      <StepTitle>{ui.pickSector}</StepTitle>
      <div className="hidden shrink-0 px-4 pt-3 lg:block">
        <StadiumMap model={model} stand={stand} hotStand={hotStand} hotSector={hotSector} onStand={goStand} onSector={goSector} onHoverStand={hoverStand} onHoverSector={hoverSector} />
      </div>
      <div className="space-y-3 p-4">
        {levels.map(({ ring, list }) => (
          <div key={ring}>
            <h3 className="mb-1.5 text-xs text-zinc-400">{ui.levels[ring]}</h3>
            <div className="flex flex-wrap gap-1.5">
              {list.map(s => (
                <button
                  key={s.id}
                  type="button"
                  aria-label={`${fill(ui.sector, { n: s.n })}, ${fill(ui.seats, { n: s.count })}`}
                  onClick={() => goSector(s.id)}
                  onPointerEnter={e => e.pointerType === 'mouse' && hoverSector(s.id)}
                  onPointerLeave={e => e.pointerType === 'mouse' && hoverSector(null)}
                  onFocus={() => hoverSector(s.id)}
                  onBlur={() => hoverSector(null)}
                  className={`font-geist-mono min-w-[3rem] rounded-md border px-2 py-2 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300/60 lg:py-1.5 ${
                    hotSector === s.id ? 'border-cyan-300 bg-cyan-300 text-[#04222b]' : 'border-white/10 bg-white/[0.04] text-zinc-200'
                  }`}
                >
                  {s.n}
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

type SeatStepProps = {
  model: StadiumModel
  section: Section
  hotSeat: number | null
  chosen: number
  hoverSeat: (i: number | null) => void
  setChosen: (i: number) => void
  goSeat: (i: number) => void
}

function SeatStep({ model, section, hotSeat, chosen, hoverSeat, setChosen, goSeat }: SeatStepProps) {
  const { t } = useLanguage()
  const ui = t.showcase.ui
  const { row, number } = model.seats
  const rows = useMemo(() => {
    const by = new Map<number, number[]>()
    for (let i = section.first; i < section.first + section.count; i++) {
      if (!by.has(row[i])) by.set(row[i], [])
      by.get(row[i])!.push(i)
    }
    by.forEach(list => list.sort((a, b) => number[a] - number[b]))
    return by
  }, [section, row, number])
  const all = Array.from(rows.keys()).sort((a, b) => a - b)
  const scroller = useRef<HTMLDivElement>(null)
  // Wide blocks scroll sideways: bring the chosen seat into view
  useEffect(() => {
    const el = scroller.current
    const seat = el?.querySelector<SVGRectElement>('[data-chosen]')
    if (el && seat) el.scrollLeft += seat.getBoundingClientRect().left - el.getBoundingClientRect().left - el.clientWidth / 2
  }, [chosen])
  const inRow = rows.get(row[chosen])!
  const select = 'w-full rounded-lg border border-white/15 bg-[#12151f] px-3 py-2 text-sm text-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300/60'
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <StepTitle>{ui.pickSeat}</StepTitle>
      <div className={`min-h-0 flex-1 overflow-y-auto overscroll-contain ${THIN_SCROLLBAR}`}>
        <div ref={scroller} className={`overflow-x-auto overscroll-x-contain py-2 ${THIN_SCROLLBAR}`}>
          <SeatMap model={model} section={section} hot={hotSeat} chosen={chosen} onHover={hoverSeat} onPick={goSeat} />
        </div>
        <p className="font-geist-mono mx-4 mb-3 rounded-md bg-emerald-400/15 py-1 text-center text-[0.6875rem] text-emerald-300">{ui.pitchSide}</p>
      </div>
      <div className="flex items-end gap-2 border-t border-white/[0.08] p-3">
        <label className="min-w-0 flex-1 text-xs text-zinc-400">
          <span className="mb-1 block">{ui.row}</span>
          <select
            className={select}
            value={row[chosen]}
            onChange={e => {
              const list = rows.get(Number(e.target.value))!
              setChosen(list.find(i => number[i] === number[chosen]) ?? list[list.length >> 1])
            }}
          >
            {all.map(r => (
              <option key={r}>{r}</option>
            ))}
          </select>
        </label>
        <label className="min-w-0 flex-1 text-xs text-zinc-400">
          <span className="mb-1 block">{ui.seat}</span>
          <select className={select} value={number[chosen]} onChange={e => setChosen(inRow.find(i => number[i] === Number(e.target.value))!)}>
            {inRow.map(i => (
              <option key={i}>{number[i]}</option>
            ))}
          </select>
        </label>
        <button type="button" onClick={() => goSeat(chosen)} className="shrink-0 rounded-lg bg-cyan-300 px-4 py-2 text-sm font-semibold text-[#04222b] transition-colors hover:bg-cyan-200">
          {ui.sit}
        </button>
      </div>
    </div>
  )
}
