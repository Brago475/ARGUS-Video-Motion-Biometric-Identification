import type { Person } from '../api'
import { pid } from '../utils/view'
import { ClockIcon } from './icons'

type Props = {
  people: Person[]
  duration: number
  faces: Record<string, string>
  target: number | null
  bPerson: number | null
  onTarget: (id: number) => void
}

const TICKS = [0, 0.25, 0.5, 0.75, 1]
const ALIGN = (f: number) => (f === 0 ? '0' : f === 1 ? '-100%' : '-50%')

/** One row per tracked person with a bar for when they were in view. A and B stand out; click a row to make it A. */
export default function PeopleTimeline({ people, duration, faces, target, bPerson, onTarget }: Props) {
  const pct = (t: number) => (duration ? Math.min(100, Math.max(0, (t / duration) * 100)) : 0)
  const role = (id: number) => (id === target ? 'a' : id === bPerson ? 'b' : '')

  return (
    <section className="panel ptl-panel" aria-label="When each person was in view">
      <div className="panel-head">
        <h2><ClockIcon size={18} />When each person was in view</h2>
        <div className="ptl-legend">
          <span className="lg a">A, current</span>
          <span className="lg b">B, comparison</span>
          <span className="lg o">Others</span>
        </div>
      </div>
      {!people.length ? (
        <p className="hint">Shows once the video is processed.</p>
      ) : (
        <div className="ptl">
          <div className="ptl-row ptl-head" aria-hidden="true">
            <span />
            <span className="ptl-axis mono">
              {TICKS.map((f) => (
                <span key={f} style={{ left: `${f * 100}%`, transform: `translateX(${ALIGN(f)})` }}>{(f * duration).toFixed(1)} s</span>
              ))}
            </span>
            <span />
          </div>
          <div className="ptl-rows">
            {people.map((p) => {
              const r = role(p.person)
              const left = pct(p.first_s)
              const width = Math.min(100 - left, Math.max(1.5, pct(p.last_s) - left))
              return (
                <button key={p.person} type="button" className={`ptl-row ${r}`} disabled={!p.captures.length}
                  onClick={() => onTarget(p.person)}
                  aria-label={`${pid(p.person)}, in view ${p.first_s.toFixed(1)} to ${p.last_s.toFixed(1)} s`}>
                  <span className="ptl-who">
                    {faces[p.person] ? <img src={faces[p.person]} alt="" /> : <span className="ptl-noface" />}
                    <span className="mono">{pid(p.person)}</span>
                    {r && <span className={`ptl-role ${r}`}>{r.toUpperCase()}</span>}
                  </span>
                  <span className="ptl-track">
                    {TICKS.map((f) => <i key={f} style={{ left: `${f * 100}%` }} />)}
                    <span className="ptl-bar" style={{ left: `${left}%`, width: `${width}%` }} />
                  </span>
                  <span className="ptl-time mono">{p.first_s.toFixed(1)} to {p.last_s.toFixed(1)} s</span>
                </button>
              )
            })}
          </div>
        </div>
      )}
      <p className="hint">Click a row to make that person A. Dimmed rows have no usable eye pictures.</p>
    </section>
  )
}