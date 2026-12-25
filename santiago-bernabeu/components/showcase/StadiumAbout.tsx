'use client'

import { useEffect, useRef } from 'react'
import { useLanguage } from '@/contexts/LanguageContext'
import { STADIUM_SOURCES } from '@/lib/stadium/sources'

export function StadiumFacts() {
  const { t } = useLanguage()
  const a = t.showcase.about
  return (
    <>
      <dl className="grid gap-x-8 gap-y-5 sm:grid-cols-2">
        {a.points.map(([title, text]) => (
          <div key={title}>
            <dt className="text-sm font-medium text-zinc-50">{title}</dt>
            <dd className="mt-1 text-sm leading-relaxed text-zinc-400">{text}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-6 text-xs leading-relaxed text-zinc-400">{a.disclaimer}</p>
      <p className="mt-2 text-xs leading-relaxed text-zinc-400">
        {a.sources}:{' '}
        {STADIUM_SOURCES.map((s, i) => (
          <span key={s.href}>
            {i > 0 && ', '}
            <a href={s.href} target="_blank" rel="noopener noreferrer" className="underline decoration-white/25 underline-offset-2 hover:text-cyan-200">
              {s.name}
            </a>
          </span>
        ))}
      </p>
    </>
  )
}

export default function StadiumAbout({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useLanguage()
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = dialog.current
    if (!d) return
    if (open && !d.open) d.showModal()
    if (!open && d.open) d.close()
  }, [open])
  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      onClick={e => e.target === dialog.current && onClose()}
      aria-labelledby="about-stadium"
      className="m-auto w-[min(40rem,calc(100vw-1.5rem))] rounded-2xl border border-white/10 bg-[#0e1119] p-0 text-zinc-200 backdrop:bg-black/60"
    >
      <div className="p-5 sm:p-7">
        <div className="mb-5 flex items-start justify-between gap-4">
          <h2 id="about-stadium" className="text-xl font-semibold tracking-tight text-zinc-50">
            {t.showcase.about.title}
          </h2>
          <button type="button" onClick={onClose} className="rounded-lg border border-white/15 px-3 py-1.5 text-sm text-zinc-200 hover:border-white/35">
            {t.showcase.ui.close}
          </button>
        </div>
        <StadiumFacts />
      </div>
    </dialog>
  )
}
