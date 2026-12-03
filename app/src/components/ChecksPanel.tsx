import type { JobView } from '../hooks/useJob'
import { shortNote } from '../utils/view'
import Panel from './Panel'
import { EyeIcon } from './icons'

type Props = { view: JobView; person: number | null }
type State = 'pass' | 'wait' | 'fail'

const REASONS_SHOWN = 4

function median(values: number[]): number | null {
  if (!values.length) return null
  const s = [...values].sort((a, b) => a - b)
  return s[Math.floor(s.length / 2)]
}

export default function ChecksPanel({ view, person }: Props) {
  const busy = view.status === 'queued' || view.status === 'running'
  const mine = person === null ? [] : view.eyes.filter((e) => e.person === person)
  const found = mine.filter((e) => e.box)
  const kept = mine.filter((e) => e.accepted)
  const rejected = found.filter((e) => !e.accepted)
  const grade = kept.some((e) => e.grade === 'high') ? 'high' : kept.length ? 'medium' : ''
  const caps = view.result?.people.find((p) => p.person === person)?.captures ?? []
  const irisInVideo = median(kept.filter((e) => e.iris).map((e) => (e.iris as number[])[2]))
  const sharpness = median(caps.map((c) => c.sharpness).filter((v): v is number => v !== undefined))

  const state = (ok: boolean): State => (ok ? 'pass' : busy ? 'wait' : 'fail')
  const checks: [string, State, string][] = [
    ['Person tracked', state(person !== null && view.frames.some((f) => f.people.some((p) => p.id === person))), ''],
    ['Face found', state(mine.some((e) => e.face)), ''],
    ['Both eyes found', state(['right', 'left'].every((s) => mine.some((e) => e.side === s && e.box))), ''],
    ['Iris visible', state(kept.length > 0), kept.length ? `${kept.length} kept` : ''],
    ['Best grade', state(grade !== ''), grade],
  ]

  const counts = new Map<string, number>()
  for (const e of rejected) {
    const reason = shortNote(e.note)
    counts.set(reason, (counts.get(reason) ?? 0) + 1)
  }
  const reasons = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, REASONS_SHOWN)

  let note = ''
  if (!busy && person !== null && !kept.length) {
    note = found.length
      ? 'Eyes were found, but none passed the checks. The reasons are below.'
      : 'No face found for this person. They may be too far away or turned away.'
  }

  return (
    <Panel title="Checks" icon={<EyeIcon size={22} />}
      right={<span className="hint">{person !== null ? `person ${person}` : ''}</span>}>
      {person === null ? (
        <p className="hint">{busy ? 'Looking for people.' : 'Checks appear once ARGUS tracks a person.'}</p>
      ) : (
        <>
          <ul className="checks">
            {checks.map(([label, s, extra]) => (
              <li key={label}>
                <span className={`dot ${s === 'pass' ? 'ok' : s === 'wait' ? 'wait' : 'off'}`} />
                <span>{label}</span>
                <span className="hint">{extra}</span>
              </li>
            ))}
          </ul>
          {note && <p className="check-note">{note}</p>}
          <div className="tiles">
            <div className="tile"><span>Kept</span><strong className="kept">{kept.length}</strong></div>
            <div className="tile"><span>Rejected</span><strong className="rejected">{rejected.length}</strong></div>
            <div className="tile"><span>Iris in video</span><strong>{irisInVideo !== null ? `${Math.round(irisInVideo)} px` : '-'}</strong></div>
            <div className="tile"><span>Sharpness</span><strong>{sharpness !== null ? Math.round(sharpness) : '-'}</strong></div>
          </div>
          {reasons.length > 0 && (
            <>
              <strong className="sub-head">Why pictures were rejected</strong>
              <ul className="reasons">
                {reasons.map(([reason, n]) => (
                  <li key={reason}><span>{reason}</span><span className="mono">{n}</span></li>
                ))}
              </ul>
            </>
          )}
        </>
      )}
    </Panel>
  )
}