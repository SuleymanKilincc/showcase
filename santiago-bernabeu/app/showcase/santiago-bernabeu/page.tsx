import type { Metadata } from 'next'
import Navbar from '@/components/Navbar'
import StadiumShowcase from '@/components/showcase/StadiumShowcase'
import { LanguageProvider } from '@/contexts/LanguageContext'
import { STADIUM_POSTER, alternatesFor } from '@/lib/seo'

const title = 'Santiago Bernabéu, the view from your seat · Süleyman Kılınç'
const description = 'Pick a stand, a block and a seat of the Santiago Bernabéu and look around the stadium in 360° from exactly there. Runs in the browser, up to live path tracing.'

export const metadata: Metadata = {
  title,
  description,
  alternates: alternatesFor('/showcase/santiago-bernabeu'),
  openGraph: { title, description, url: '/showcase/santiago-bernabeu', images: [STADIUM_POSTER] },
}

// The page is one full-screen scene, so it has no footer. It is dark in both themes.
export default function SantiagoBernabeu() {
  return (
    <LanguageProvider>
      <main className="relative">
        <div className="theme-dark">
          <Navbar />
        </div>
        <StadiumShowcase />
      </main>
    </LanguageProvider>
  )
}
