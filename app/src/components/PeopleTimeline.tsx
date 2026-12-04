import type { Person } from '../api'
import { pid } from '../utils/view'
import { VideoIcon } from './icons'

type Props = {
  people: Person[]
  duration: number
  colors: Record<number, string>
  target: number | null
  onTarget: (id: number) => void
}

/** When each tracked person was in view; the chosen person stands out. */
export default function PeopleTimeline({ people, duration, colors, target, onTarget }: Props) {
  const pct = (t: number) => (duration ? Math.min(100, Math.max(0, (t / duration) * 100)) : 0)

  return (
    <section className="panel" aria-label="Timeline of everyone tracked">
      <div className="panel-head">
        <h2><VideoIcon size={18} />Timeline, everyone tracked</h2>
        {target !== null && <span className="hint">{pid(target)} selected</span>}
      </div>
      {!people.length ? (
        <p className="hint">The timeline shows once the video is processed.</p>
      ) : (
        <>
          <div className="ptl">
            {people.map((p) => {
              const left = pct(p.first_s)
              const width = Math.max(1, pct(p.last_s) - left)
              return (
                <button key={p.person} type="button" className={`ptl-row ${p.person === target ? 'on' : ''}`}
                  disabled={!p.captures.length} onClick={() => onTarget(p.person)}
                  aria-label={`${pid(p.person)}, ${p.first_s.toFixed(1)} to ${p.last_s.toFixed(1)} s`}>
                  <span className="ptl-id mono" style={{ color: colors[p.person] }}>{pid(p.person)}</span>
                  <span className="ptl-track">
                    <span style={{ left: `${left}%`, width: `${Math.min(width, 100 - left)}%`, background: colors[p.person] }} />
                  </span>
                </button>
              )
            })}
          </div>
          <div className="ptl-axis mono"><span>0 s</span><span>{(duration / 2).toFixed(1)} s</span><span>{duration.toFixed(1)} s</span></div>
        </>
      )}
    </section>
  )
}