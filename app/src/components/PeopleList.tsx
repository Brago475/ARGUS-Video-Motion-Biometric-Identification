import type { CSSProperties } from 'react'
import type { JobView } from '../hooks/useJob'
import { eyesText } from '../utils/target'
import { pid } from '../utils/view'
import { InfoIcon, LayersIcon } from './icons'

type Props = {
  view: JobView
  faces: Record<string, string>
  colors: Record<number, string>
  target: number | null
  checked: Set<number>
  showAll: boolean
  onShowAll: (v: boolean) => void
  onTarget: (id: number) => void
  onToggle: (id: number) => void
  onCard?: (id: number) => void
}

/** Everyone tracked in the video: pick one as A, tick several to search them all. */
export default function PeopleList({ view, faces, colors, target, checked, showAll, onShowAll, onTarget, onToggle, onCard }: Props) {
  const people = view.result?.people ?? []
  const withEyes = people.filter((p) => p.captures.length).length
  const shown = showAll ? people : people.filter((p) => p.captures.length)

  return (
    <section className="panel pl-panel" aria-label="People tracked">
      <div className="panel-head">
        <h2><LayersIcon size={18} />People tracked ({people.length})</h2>
        <label className="hint pl-toggle">
          <input type="checkbox" checked={showAll} onChange={(e) => onShowAll(e.target.checked)} />
          Show people without eyes
        </label>
      </div>
      {!view.result ? (
        <p className="hint">People show once the video is processed.</p>
      ) : (
        <>
          <p className="panel-sub">{withEyes} with usable eyes. Click one to make it A, tick several to search them all.</p>
          <ul className="pl-list">
            {shown.map((p) => {
              const usable = p.captures.length > 0
              return (
                <li key={p.person} className={`pl-row ${p.person === target ? 'on' : ''} ${usable ? '' : 'dim'} ${onCard ? 'has-card' : ''}`}
                  style={{ '--pc': colors[p.person] } as CSSProperties}>
                  <input type="checkbox" aria-label={`Search ${pid(p.person)}`} checked={checked.has(p.person)} disabled={!usable}
                    onChange={() => onToggle(p.person)} />
                  <button type="button" className="pl-main" disabled={!usable} onClick={() => onTarget(p.person)}>
                    {faces[p.person] ? <img className="pl-face" src={faces[p.person]} alt="" /> : <span className="pl-face" />}
                    <span className="pl-id">{pid(p.person)}</span>
                    <span className="pl-meta">
                      <span className="mono">{p.first_s.toFixed(1)} to {p.last_s.toFixed(1)} s</span>
                      <span className="hint">{usable ? `${p.captures.length} pictures, ${eyesText(p.captures)}` : p.status}</span>
                    </span>
                  </button>
                  {onCard && (
                    <button type="button" className="pl-card" aria-label={`Open ${pid(p.person)} card`} title="Open person card"
                      onClick={() => onCard(p.person)}>
                      <InfoIcon size={16} />
                    </button>
                  )}
                </li>
              )
            })}
          </ul>
        </>
      )}
    </section>
  )
}