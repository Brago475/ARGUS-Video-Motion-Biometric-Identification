import { useRef, useState } from 'react'
import type { JobView } from '../hooks/useJob'
import { personLabel } from '../utils/view'
import type { Pick } from './EyeInspector'
import { ChevronIcon, EyeIcon, StarIcon } from './icons'
import '../styles/gallery.css'

type Filter = 'left' | 'right' | 'best'
type Card = { key: string; image: string; iris?: string; side: string; rank: number | null; top: string; bottom: string }

type Props = {
  view: JobView
  people: number[]
  person: number | null
  pick: Pick | null
  onPickPerson: (id: number) => void
  onSelect: (p: Pick) => void
}

/** Kept eye pictures for the chosen person, filtered by eye or best, shown as the original or the iris map. */
export default function EyeGallery({ view, people, person, pick, onPickPerson, onSelect }: Props) {
  const [filter, setFilter] = useState<Filter>('left')
  const [map, setMap] = useState(false)
  const track = useRef<HTMLDivElement>(null)
  const done = view.result?.people.find((p) => p.person === person)

  let cards: Card[] = []
  let counts = { left: 0, right: 0, best: 0 }
  if (done) {
    const ranked = done.captures.map((c) => ({ c, rank: done.captures.filter((x) => x.side === c.side).indexOf(c) }))
    counts = {
      left: ranked.filter((r) => r.c.side === 'left').length,
      right: ranked.filter((r) => r.c.side === 'right').length,
      best: ranked.filter((r) => r.rank === 0).length,
    }
    cards = ranked
      .filter((r) => (filter === 'best' ? r.rank === 0 : r.c.side === filter))
      .map((r) => ({
        key: `${r.c.side}-${r.rank}`, image: r.c.image, iris: r.c.iris, side: r.c.side, rank: r.rank,
        top: `F ${r.c.frame}`, bottom: r.c.score !== undefined ? `Q: ${r.c.score.toFixed(2)}` : r.c.grade,
      }))
  } else if (person !== null) {
    const kept = view.eyes.filter((e) => e.person === person && e.accepted && e.image)
    counts = { left: kept.filter((e) => e.side === 'left').length, right: kept.filter((e) => e.side === 'right').length, best: 0 }
    cards = kept.filter((e) => filter === 'best' || e.side === filter).slice(-12).map((e) => ({
      key: String(e.n), image: e.image ?? '', side: e.side, rank: null, top: `${e.t.toFixed(1)} s`, bottom: e.grade,
    }))
  }

  const scroll = (dir: number) => track.current?.scrollBy({ left: dir * 300, behavior: 'smooth' })
  const isOn = (c: Card) => c.rank !== null && pick?.person === person && pick.side === c.side && pick.rank === c.rank
  const shown = (c: Card) => (map && c.iris ? c.iris : c.image)

  return (
    <section className="panel eye-gallery" aria-label="Eye gallery">
      <div className="panel-head">
        <h2><EyeIcon size={20} />Eye gallery</h2>
        <div className="strip-tools">
          {people.length > 1 && (
            <div className="person-tabs" role="group" aria-label="Person">
              {people.map((id) => (
                <button key={id} type="button" className={`tab ${id === person ? 'on' : ''}`} onClick={() => onPickPerson(id)}>
                  {personLabel(view, id)}
                </button>
              ))}
            </div>
          )}
          <div className="person-tabs" role="group" aria-label="Filter">
            {(['left', 'right', 'best'] as Filter[]).map((f) => (
              <button key={f} type="button" className={`tab ${filter === f ? 'on' : ''}`} aria-pressed={filter === f} onClick={() => setFilter(f)}>
                {f === 'best' ? `Best (${counts.best})` : `${f[0].toUpperCase()}${f.slice(1)} eye (${counts[f]})`}
              </button>
            ))}
          </div>
          <button type="button" className={`tab ${map ? 'on' : ''}`} aria-pressed={map} disabled={!done}
            onClick={() => setMap(!map)}>
            Iris map
          </button>
        </div>
      </div>

      {!cards.length ? (
        <p className="hint">{person === null ? 'Eye pictures appear once ARGUS finds a person.' : 'No kept pictures for this eye yet.'}</p>
      ) : (
        <div className="gallery">
          <button type="button" className="gal-arrow" aria-label="Scroll left" onClick={() => scroll(-1)}>
            <span className="flip"><ChevronIcon /></span>
          </button>
          <div className="gal-track" ref={track}>
            {cards.map((c) => (
              <button key={c.key} type="button" className={`gal-card ${isOn(c) ? 'on' : ''}`} disabled={c.rank === null}
                onClick={() => person !== null && c.rank !== null && onSelect({ person, side: c.side, rank: c.rank })}>
                <span className="gal-img">
                  <img src={shown(c)} alt={`${c.side} eye${map ? ' iris map' : ''}, ${c.top}`} />
                  {c.rank === 0 && <span className="best-badge"><StarIcon size={12} />Best</span>}
                  <span className={`side-dot ${c.side}`}>{c.side === 'right' ? 'R' : 'L'}</span>
                </span>
                <span className="gal-meta mono"><span>{c.top}</span><span>{c.bottom}</span></span>
              </button>
            ))}
          </div>
          <button type="button" className="gal-arrow" aria-label="Scroll right" onClick={() => scroll(1)}><ChevronIcon /></button>
        </div>
      )}
    </section>
  )
}