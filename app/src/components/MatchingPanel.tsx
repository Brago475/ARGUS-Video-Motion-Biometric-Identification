import type { TopMatch } from '../api'
import type { JobView } from '../hooks/useJob'
import Panel from './Panel'
import { EyeIcon, LayersIcon } from './icons'

type Props = { view: JobView; person: number | null; matchLine?: number }

const who = (m: { subject: string; name: string }) => (m.name ? `${m.name} (${m.subject})` : m.subject)
const clamp = (v: number) => Math.min(1, Math.max(0, v))

function verdict(status: string, best: TopMatch | undefined, subject: string): [string, string] {
  if (status === 'matched' && best) return [`Matched ${who(best)}`, 'kept']
  if (status === 'new subject') return [`New person, saved as ${subject}`, 'new']
  return ['No match above the line (search only, not saved)', 'none']
}

export default function MatchingPanel({ view, person, matchLine }: Props) {
  const match = view.matches.find((m) => m.person === person)
  const line = matchLine ?? 0

  let body
  if (!view.info) {
    body = (
      <div className="match-empty">
        <EyeIcon size={44} />
        <strong>No matches yet</strong>
        <p>Upload a video to see match results and scores.</p>
      </div>
    )
  } else if (!match) {
    const text = view.status === 'done' ? 'No usable eye for this person.' : 'Matching runs when the video is done.'
    body = <div className="match-empty"><p>{text}</p></div>
  } else {
    const [text, tone] = verdict(match.status, match.top[0], match.subject)
    const best = match.top[0]
    body = (
      <>
        <p className={`verdict ${tone}`}>{text}</p>
        {match.top.length === 0 && <p className="hint">Nobody saved yet to compare with.</p>}
        {match.top.slice(0, 5).map((t, i) => (
          <div className={`match-row ${i === 0 && match.status === 'matched' ? 'win' : ''}`} key={t.subject}>
            <span className="match-name">{who(t)}</span>
            <div className="match-bar">
              <div className="match-fill" style={{ width: `${clamp(t.score) * 100}%` }} />
              <span className="match-line" style={{ left: `${clamp(line) * 100}%` }} />
            </div>
            <span className="mono">{t.score.toFixed(2)}</span>
          </div>
        ))}
        {best && Object.keys(best.sides).length > 0 && (
          <div className="eye-scores">
            {['right', 'left'].filter((s) => s in best.sides).map((s) => (
              <div className="eye-score" key={s}>
                <span>{s === 'right' ? 'Right eye' : 'Left eye'}</span>
                <span className="mono">{best.sides[s].toFixed(2)}</span>
              </div>
            ))}
          </div>
        )}
      </>
    )
  }

  return (
    <Panel title="Matching" icon={<LayersIcon size={22} />}
      right={
        <span className="line-box">
          <span className="hint">Match line</span>
          <span className="mono value">{matchLine !== undefined ? matchLine.toFixed(2) : '-'}</span>
        </span>
      }>
      {body}
    </Panel>
  )
}