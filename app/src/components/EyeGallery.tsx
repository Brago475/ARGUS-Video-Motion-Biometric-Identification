import { useRef, useState } from 'react'
import type { JobView } from '../hooks/useJob'
import { personTag } from '../utils/view'
import type { Pick } from './EyeInspector'
import { ChevronIcon, EyeIcon, StarIcon } from './icons'
import '../styles/gallery.css'

const MAX_TABS = 4

type Card = { key: string; image: string; iris?: string; side: string; rank: number | null; top: string; bottom: string }

type Props = {
  view: JobView
  people: number[]
  person: number | null
  pick: Pick | null
  onPickPerson: (id: number) => void
  onSelect: (p: Pick) => void
}

type RowProps = {
  side: string
  cards: Card[]
  count: number
  map: boolean
  isOn: (c: Card) => boolean
  onPick: (c: Card) => void
}

/** One eye's pictures in a scrolling row. */
function GalleryRow({ side, cards, count, map, isOn, onPick }: RowProps) {
  const track = useRef<HTMLDivElement>(null)
  const scroll = (dir: number) => track.current?.scrollBy({ left: dir * 280, behavior: 'smooth' })
  const name = side === 'left' ? 'Left eye' : 'Right eye'

  return (
    <div className="gal-row">
      <span className={`gal-row-label ${side}`}>{name}<span className="mono">{count}</span></span>
      <button type="button" className="gal-arrow" aria-label={`Scroll ${name} left`} disabled={!cards.length} onClick={() => scroll(-1)}>
        <span className="flip"><ChevronIcon /></span>
      </button>
      {cards.length ? (
        <div className="gal-track" ref={track}>
          {cards.map((c) => (
            <button key={c.key} type="button" className={`gal-card ${isOn(c) ? 'on' : ''}`} disabled={c.rank === null}
              onClick={() => onPick(c)}>
              <span className="gal-img">
                <img src={map && c.iris ? c.iris : c.image} alt={`${name}${map ? ' iris map' : ''}, ${c.top}`} />
                {c.rank === 0 && <span className="best-badge"><StarIcon size={12} />Best</span>}
              </span>
              <span className="gal-meta mono"><span>{c.top}</span><span>{c.bottom}</span></span>
            </button>
          ))}
        </div>
      ) : (
        <p className="hint gal-empty">No kept pictures for this eye yet.</p>
      )}
      <button type="button" className="gal-arrow" aria-label={`Scroll ${name} right`} disabled={!cards.length} onClick={() => scroll(1)}>
        <ChevronIcon />
      </button>
    </div>
  )
}

/** Kept eye pictures for the chosen person: left eye on top, right eye below, as the original or the iris map. */
export default function EyeGallery({ view, people, person, pick, onPickPerson, onSelect }: Props) {
  const [bestOnly, setBestOnly] = useState(false)
  const [map, setMap] = useState(false)
  const done = view.result?.people.find((p) => p.person === person)

  let cards: Card[] = []
  if (done) {
    cards = done.captures.map((c) => {
      const rank = done.captures.filter((x) => x.side === c.side).indexOf(c)
      return {
        key: `${c.side}-${rank}`, image: c.image, iris: c.iris, side: c.side, rank,
        top: `F ${c.frame}`, bottom: c.score !== undefined ? `Q: ${c.score.toFixed(2)}` : c.grade,
      }
    })
  } else if (person !== null) {
    cards = view.eyes.filter((e) => e.person === person && e.accepted && e.image).slice(-24).map((e) => ({
      key: String(e.n), image: e.image ?? '', side: e.side, rank: null, top: `${e.t.toFixed(1)} s`, bottom: e.grade,
    }))
  }

  const ofSide = (side: string) => cards.filter((c) => c.side === side)
  const shown = (side: string) => ofSide(side).filter((c) => !bestOnly || c.rank === 0)
  const isOn = (c: Card) => c.rank !== null && pick?.person === person && pick.side === c.side && pick.rank === c.rank
  const choose = (c: Card) => person !== null && c.rank !== null && onSelect({ person, side: c.side, rank: c.rank })

  return (
    <section className="panel eye-gallery" aria-label="Eye gallery">
      <div className="panel-head">
        <h2><EyeIcon size={20} />Eye gallery</h2>
        <div className="strip-tools">
          {people.length > MAX_TABS ? (
            <select className="gal-select" aria-label="Person" value={person ?? ''} onChange={(e) => onPickPerson(Number(e.target.value))}>
              {people.map((id) => <option key={id} value={id}>{personTag(view, id)}</option>)}
            </select>
          ) : people.length > 1 && (
            <div className="person-tabs" role="group" aria-label="Person">
              {people.map((id) => (
                <button key={id} type="button" className={`tab ${id === person ? 'on' : ''}`} onClick={() => onPickPerson(id)}>
                  {personTag(view, id)}
                </button>
              ))}
            </div>
          )}
          <button type="button" className={`tab ${bestOnly ? 'on' : ''}`} aria-pressed={bestOnly} disabled={!done}
            onClick={() => setBestOnly(!bestOnly)}>
            Best only
          </button>
          <button type="button" className={`tab ${map ? 'on' : ''}`} aria-pressed={map} disabled={!done}
            onClick={() => setMap(!map)}>
            Iris map
          </button>
        </div>
      </div>

      {person === null ? (
        <p className="hint">Eye pictures appear once ARGUS finds a person.</p>
      ) : (
        <div className="gal-rows">
          {['left', 'right'].map((side) => (
            <GalleryRow key={side} side={side} cards={shown(side)} count={ofSide(side).length} map={map} isOn={isOn} onPick={choose} />
          ))}
        </div>
      )}
    </section>
  )
}