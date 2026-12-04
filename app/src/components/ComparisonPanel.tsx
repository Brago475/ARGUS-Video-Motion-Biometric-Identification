import { useState, type ReactNode } from 'react'
import type { Capture, Comparison } from '../api'
import { bestOf } from '../utils/target'
import ScoreGrid from './ScoreGrid'
import { SwapIcon } from './icons'

type Props = {
  cmp: Comparison | null
  loading: boolean
  error: string
  aLabel: string
  bLabel: string
  aFace?: string
  bFace?: string
}

type Tab = 'side' | 'grid' | 'summary'

const TABS: [Tab, string][] = [['side', 'Side by side'], ['grid', 'Picture by picture'], ['summary', 'Summary']]
const GOOD_GRADES = ['high', 'medium']
const SIDES = ['right', 'left'] as const

/** A and B side by side: face, right eye and left eye, with each eye's score between them. */
export default function ComparisonPanel({ cmp, loading, error, aLabel, bLabel, aFace, bFace }: Props) {
  const [tab, setTab] = useState<Tab>('side')
  const [map, setMap] = useState(false)

  const line = cmp?.match_line ?? 0
  const pairs = cmp ? Object.values(cmp.sides).flatMap((s) => s.grid.flat()) : []
  const above = pairs.filter((v) => v >= line).length

  const pic = (c: Capture | undefined, alt: string) =>
    c ? <img src={map && c.iris ? c.iris : c.image} alt={`${alt}${map ? ', iris map' : ''}`} /> : <span className="hint">No picture</span>

  const row = (label: string, a: ReactNode, b: ReactNode, score: number | null, note: string) => (
    <div className="sbs-row">
      <div className="sbs-pic a">{a}</div>
      <div className="sbs-mid">
        <span className="hint">{label}</span>
        {score !== null
          ? <strong className={`mono ${score >= line ? 'tone-good' : 'tone-none'}`}>{score.toFixed(2)}</strong>
          : <span className="hint sbs-note">{note}</span>}
      </div>
      <div className="sbs-pic b">{b}</div>
    </div>
  )

  const checks = (side: 'right' | 'left') => {
    if (!cmp) return null
    const a = bestOf(cmp.a.captures, side)
    const b = bestOf(cmp.b.captures, side)
    const item = (ok: boolean, text: string) => <li><span className={ok ? 'ok' : 'warn'}>{ok ? '\u2713' : '!'}</span> {text}</li>
    return (
      <ul className="cp-checks">
        <li><strong className={`eye-name ${side}`}>{side === 'right' ? 'Right eye' : 'Left eye'}</strong></li>
        {item(!!a?.iris && !!b?.iris, 'Iris found by At-UNet on both')}
        {item(!!a?.iris_px && !!b?.iris_px, `Iris ${a?.iris_px ?? '-'} px and ${b?.iris_px ?? '-'} px`)}
        {item(!!a?.sharpness && !!b?.sharpness, `Sharpness ${a?.sharpness ?? '-'} and ${b?.sharpness ?? '-'}`)}
        {item(GOOD_GRADES.includes(a?.grade ?? '') && GOOD_GRADES.includes(b?.grade ?? ''), `Quality ${a?.grade ?? '-'} and ${b?.grade ?? '-'}`)}
      </ul>
    )
  }

  return (
    <section className="panel cp-panel" aria-label="Comparison">
      <div className="panel-head">
        <h2><SwapIcon size={18} />A and B</h2>
        <div className="seg-row" role="tablist" aria-label="Comparison view">
          {TABS.map(([key, label]) => (
            <button key={key} type="button" role="tab" aria-selected={tab === key} className={tab === key ? 'on' : ''} onClick={() => setTab(key)}>{label}</button>
          ))}
        </div>
      </div>

      {error && <p className="error">{error}</p>}
      {!cmp ? (
        <p className="hint">{loading ? 'Comparing' : 'Pick A, search, and click a match to see A and B side by side.'}</p>
      ) : (
        <>
          <div className={`cp-verdict ${cmp.matched ? 'same' : 'diff'}`}>
            <div className="cp-verdict-score">
              <span className="hint">Match score</span>
              <strong className="mono">{cmp.score !== null ? cmp.score.toFixed(2) : '-'}</strong>
            </div>
            <span className={`ml-badge ${cmp.matched ? 'tone-good' : 'tone-none'}`}>{cmp.matched ? 'Same person' : 'Different person'}</span>
            <span className="hint cp-verdict-meta">Match line {line.toFixed(2)}. {above} of {pairs.length} picture pairs above it.</span>
          </div>

          {tab === 'side' && (
            <div className="sbs">
              <div className="sbs-head">
                <span className="sbs-who a"><strong>A, {aLabel}</strong><span className="hint">{cmp.a.code}{cmp.a.location ? `, ${cmp.a.location}` : ''}</span></span>
                <div className="seg-row" role="group" aria-label="Picture view">
                  <button type="button" className={!map ? 'on' : ''} aria-pressed={!map} onClick={() => setMap(false)}>Original</button>
                  <button type="button" className={map ? 'on' : ''} aria-pressed={map} onClick={() => setMap(true)}>Iris map</button>
                </div>
                <span className="sbs-who b"><strong>B, {bLabel}</strong><span className="hint">{cmp.b.code}{cmp.b.location ? `, ${cmp.b.location}` : ''}</span></span>
              </div>
              {row('Face',
                aFace ? <img src={aFace} alt="Face of A" /> : <span className="hint">No face</span>,
                bFace ? <img src={bFace} alt="Face of B" /> : <span className="hint">No face</span>,
                null, 'For reference, not scored')}
              {SIDES.map((s) => row(
                s === 'right' ? 'Right eye' : 'Left eye',
                pic(bestOf(cmp.a.captures, s), `A ${s} eye`),
                pic(bestOf(cmp.b.captures, s), `B ${s} eye`),
                cmp.sides[s]?.score ?? null, 'Not both'))}
            </div>
          )}

          {tab === 'grid' && (
            <div className="cp-grids">
              {SIDES.map((s) => (
                <div key={s} className="cp-grid">
                  <strong className={`eye-name ${s}`}>{s === 'right' ? 'Right eye' : 'Left eye'}</strong>
                  {cmp.sides[s] ? <ScoreGrid grid={cmp.sides[s].grid} line={line} /> : <p className="hint">Only one of the two has this eye.</p>}
                </div>
              ))}
            </div>
          )}

          {tab === 'summary' && (
            <div className="cp-summary">
              <p>
                <strong>A ({aLabel})</strong> against <strong>B ({bLabel})</strong>: combined score{' '}
                <strong className="mono">{cmp.score !== null ? cmp.score.toFixed(2) : '-'}</strong>, {cmp.matched ? 'above' : 'below'} the
                match line of {line.toFixed(2)}, so ARGUS calls them the <strong>{cmp.matched ? 'same person' : 'different people'}</strong>.
              </p>
              <p>
                {SIDES.filter((s) => cmp.sides[s]).map((s) => `${s === 'right' ? 'Right' : 'Left'} eye ${cmp.sides[s].score.toFixed(2)}`).join(', ')}.
                {' '}{above} of {pairs.length} picture pairs are above the line.
              </p>
              <p className="hint">
                A: {cmp.a.code}, {cmp.a.title}{cmp.a.location ? `, ${cmp.a.location}` : ''}. B: {cmp.b.code}, {cmp.b.title}{cmp.b.location ? `, ${cmp.b.location}` : ''}.
              </p>
              <div className="cp-check-grid">{checks('right')}{checks('left')}</div>
            </div>
          )}
        </>
      )}
    </section>
  )
}