import type { JobView } from '../hooks/useJob'
import { shortNote } from '../utils/view'
import Panel from './Panel'
import { CheckIcon, ClockIcon, CloseIcon, EyeIcon } from './icons'

type Props = { view: JobView; person: number | null }
type State = 'pass' | 'wait' | 'fail'

const REASONS_SHOWN = 4
const ICONS = { pass: <CheckIcon size={13} />, wait: <ClockIcon size={13} />, fail: <CloseIcon size={13} /> }

export default function ChecksPanel({ view, person }: Props) {
  const busy = view.status === 'queued' || view.status === 'running'
  const mine = person === null ? [] : view.eyes.filter((e) => e.person === person)
  const found = mine.filter((e) => e.box)
  const kept = mine.filter((e) => e.accepted)
  const grade = kept.some((e) => e.grade === 'high') ? 'high' : kept.length ? 'medium' : ''
  const size = view.start?.size ?? view.result?.size ?? view.frames[0]?.size

  const state = (ok: boolean): State => (ok ? 'pass' : busy || view.status === 'idle' ? 'wait' : 'fail')
  const rows: [string, State, string][] = [
    ['Video readable', state(view.frames.length > 0 || view.status === 'done'), size ? `${size[0]} x ${size[1]}` : ''],
    ['Person tracked', state(person !== null), person !== null ? `person ${person}` : ''],
    ['Face found', state(mine.some((e) => e.face)), ''],
    ['Both eyes found', state(['right', 'left'].every((s) => mine.some((e) => e.side === s && e.box))), ''],
    ['Iris visible', state(kept.length > 0), kept.length ? `${kept.length} kept` : ''],
    ['Best grade', state(grade !== ''), grade],
  ]
  const passed = rows.filter((r) => r[1] === 'pass').length

  const counts = new Map<string, number>()
  for (const e of found) {
    if (!e.accepted) {
      const reason = shortNote(e.note)
      counts.set(reason, (counts.get(reason) ?? 0) + 1)
    }
  }
  const reasons = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, REASONS_SHOWN)

  let note = ''
  if (!busy && person !== null && !kept.length) {
    note = found.length
      ? 'Eyes were found, but none passed the checks. The reasons are below.'
      : 'No face found for this person. They may be too far away or turned away.'
  }

  return (
    <Panel title="Checks" icon={<EyeIcon size={20} />}
      subtitle={person !== null ? `For person ${person}. All must pass before matching.` : 'Run on every person ARGUS tracks.'}
      right={<span className={`badge-count ${passed === rows.length ? 'ok' : ''}`}>{passed}/{rows.length}</span>}>
      <ul className="check-rows">
        {rows.map(([label, s, value]) => (
          <li key={label}>
            <span className={`check-icon ${s}`}>{ICONS[s]}</span>
            <span>{label}</span>
            <span className="val">{value}</span>
          </li>
        ))}
      </ul>
      {note && <p className="check-note">{note}</p>}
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
    </Panel>
  )
}