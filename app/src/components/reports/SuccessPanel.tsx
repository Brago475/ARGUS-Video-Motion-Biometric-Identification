import { useEffect, useState } from 'react'
import { getSuccess, NoSuccessScore, type SuccessRow, type SuccessScore } from '../../reportApi'
import { CheckIcon } from '../icons'
import '../../styles/success.css'

type Props = { tick: number }

const NAMES: Record<string, string> = { cremad: 'CREMA-D', mead: 'MEAD', ravdess: 'RAVDESS', vidtimit: 'VidTIMIT' }

const num = (row: SuccessRow | undefined, key: string) => (row && typeof row[key] === 'number' ? (row[key] as number) : null)
const pct = (v: number | null, digits = 1) => (v === null ? '-' : `${(v * 100).toFixed(digits)}%`)
const range = (low: number | null, high: number | null) => (low === null || high === null ? '' : `95% range ${pct(low)} to ${pct(high)}`)
const tone = (v: number | null) => (v === null ? '' : v >= 0.9 ? 'good' : v >= 0.6 ? 'warn' : 'bad')
const when = (iso: string) =>
  new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit' })

/** A thin bar; "score" bars are colored by how good the value is, "flow" bars use one accent color. */
function Bar({ value, kind = 'score' }: { value: number | null; kind?: 'score' | 'flow' }) {
  return (
    <div className="sc-bar">
      <div className={`sc-fill ${kind === 'flow' ? 'flow' : tone(value)}`}
        style={{ width: `${Math.max(0, Math.min(1, value ?? 0)) * 100}%` }} />
    </div>
  )
}

/** The paper's success score: overall accuracy with 95% ranges, each dataset, the ChokePoint funnel, and the score over time. */
export default function SuccessPanel({ tick }: Props) {
  const [data, setData] = useState<SuccessScore | null>(null)
  const [missing, setMissing] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    getSuccess()
      .then((s) => {
        setData(s)
        setMissing('')
        setError('')
      })
      .catch((err: Error) => (err instanceof NoSuccessScore ? setMissing(err.message) : setError(err.message)))
  }, [tick])

  const head = (right?: React.ReactNode) => (
    <div className="panel-head">
      <h2><CheckIcon size={18} />Success score</h2>
      {right}
    </div>
  )

  if (!data) {
    return (
      <section className="panel sc-panel" aria-label="Success score">
        {head()}
        {missing ? <p className="hint">{missing}</p> : error ? <p className="error">{error}</p> : <p className="hint">Loading</p>}
      </section>
    )
  }

  const all = data.summary.find((r) => r.scope === 'all')
  const datasets = data.summary.filter((r) => r.scope !== 'all')
  const tar = data.tar_far !== null ? `tar_at_far_${data.tar_far * 100}pct` : ''
  const tarLabel = data.tar_far !== null ? `TAR at ${data.tar_far * 100}% FAR` : 'TAR'
  const f = data.funnel
  const cp = data.chokepoint
  const steps: [string, number, number][] = [
    ['People walking past', f.people, f.people],
    ['Found by tracking', f.found, f.people],
    ['Tracks with a usable eye', f.usable_tracks, f.tracks],
    ['Eye pictures kept', f.eyes_kept, f.eyes_seen],
  ]

  return (
    <section className="panel sc-panel" aria-label="Success score">
      {head(
        <span className="hint">
          Scored {when(data.scored_at)}{data.version ? `, v${data.version}` : ''}
          {data.draws ? `, ${data.draws.toLocaleString()} resamples` : ''}
        </span>,
      )}

      <div className="sc-tiles">
        <div className={`sc-tile sc-main ${tone(num(all, 'rank1'))}`}>
          <span className="hint">Overall Rank-1</span>
          <strong className="mono">{pct(num(all, 'rank1'))}</strong>
          <span className="hint">{range(num(all, 'rank1_low'), num(all, 'rank1_high'))}</span>
        </div>
        <div className="sc-tile">
          <span className="hint">EER</span>
          <strong className="mono">{pct(num(all, 'eer'), 2)}</strong>
          <span className="hint">{range(num(all, 'eer_low'), num(all, 'eer_high'))}</span>
        </div>
        <div className="sc-tile">
          <span className="hint">{tarLabel}</span>
          <strong className="mono">{pct(num(all, tar))}</strong>
          <span className="hint">{range(num(all, `${tar}_low`), num(all, `${tar}_high`))}</span>
        </div>
        <div className="sc-tile">
          <span className="hint">At the match line {data.match_line.toFixed(2)}</span>
          <strong className="mono">{pct(num(all, 'tar_at_line'))}</strong>
          <span className="hint">true matches accepted, {pct(num(all, 'far_at_line'))} wrong people let through</span>
        </div>
        <div className="sc-tile">
          <span className="hint">Test set</span>
          <strong className="mono">{num(all, 'subjects') ?? '-'}</strong>
          <span className="hint">people, {(num(all, 'probes') ?? 0).toLocaleString()} videos never seen in training</span>
        </div>
      </div>

      <div className="sc-body">
        <div>
          <h3 className="sc-title">By dataset</h3>
          <table className="sc-table">
            <thead>
              <tr><th>Dataset</th><th>People</th><th>Rank-1</th><th /><th>95% range</th></tr>
            </thead>
            <tbody>
              {datasets.map((r) => (
                <tr key={r.scope}>
                  <td>{NAMES[r.scope] ?? r.scope}</td>
                  <td className="mono">{num(r, 'subjects') ?? '-'}</td>
                  <td className="sc-bar-cell"><Bar value={num(r, 'rank1')} /></td>
                  <td className="mono">{pct(num(r, 'rank1'))}</td>
                  <td className="mono hint">{pct(num(r, 'rank1_low'))} to {pct(num(r, 'rank1_high'))}</td>
                </tr>
              ))}
              {cp && (
                <tr>
                  <td>ChokePoint</td>
                  <td className="mono">-</td>
                  <td className="sc-bar-cell"><Bar value={cp.rank1} /></td>
                  <td className="mono">{pct(cp.rank1)}</td>
                  <td className="hint">{cp.pairs ?? '-'} cross-location pairs</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div>
          <h3 className="sc-title">ChokePoint funnel</h3>
          <div className="sc-funnel">
            {steps.map(([label, n, of]) => {
              const share = of ? n / of : null
              return (
                <div key={label} className="sc-step">
                  <div className="sc-step-line">
                    <span>{label}</span>
                    <span className="mono">{n.toLocaleString()}{of && n !== of ? ` of ${of.toLocaleString()} (${pct(share)})` : ''}</span>
                  </div>
                  <Bar value={share} kind="flow" />
                </div>
              )
            })}
            {f.top_reason && <span className="hint">Top rejection reason: {f.top_reason}</span>}
          </div>
        </div>
      </div>

      {data.history.length > 0 && (
        <div className="sc-history">
          <h3 className="sc-title">Score over time</h3>
          <table className="sc-table">
            <thead>
              <tr><th>Scored</th><th>Version</th><th>Rank-1</th><th>95% range</th><th>EER</th><th>{tarLabel}</th></tr>
            </thead>
            <tbody>
              {data.history.map((h) => (
                <tr key={h.scored_at}>
                  <td>{when(h.scored_at)}</td>
                  <td className="mono">{h.version}</td>
                  <td className="mono">{pct(h.rank1)}</td>
                  <td className="mono hint">{pct(h.rank1_low)} to {pct(h.rank1_high)}</td>
                  <td className="mono">{pct(h.eer, 2)}</td>
                  <td className="mono">{pct(h.tar)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <p className="hint">
        Ranges are 95% confidence intervals from resampling test people. ChokePoint is matched across camera locations,
        so it is scored separately from the same-camera datasets.
      </p>
    </section>
  )
}