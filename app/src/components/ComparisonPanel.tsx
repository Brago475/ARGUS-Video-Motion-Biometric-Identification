import { useEffect, useState } from 'react'
import type { Capture, Comparison } from '../api'
import { clamp } from '../utils/compare'
import { bestOf, type Side } from '../utils/target'
import ScoreGrid from './ScoreGrid'
import { SwapIcon } from './icons'

type Props = { cmp: Comparison | null; side: Side; loading: boolean; error: string; aLabel: string; bLabel: string }
type Tab = 'iris' | 'grid' | 'summary'

const TABS: [Tab, string][] = [['iris', 'Iris detail'], ['grid', 'Picture by picture'], ['summary', 'Summary']]
const GOOD_GRADES = ['high', 'medium']

/** A against B: both eyes, the score, the iris checks, every picture pair, and a written summary. */
export default function ComparisonPanel({ cmp, side, loading, error, aLabel, bLabel }: Props) {
  const [tab, setTab] = useState<Tab>('iris')
  const [eye, setEye] = useState<'right' | 'left'>('right')

  useEffect(() => {
    if (side !== 'both') setEye(side)
  }, [side])

  const line = cmp?.match_line ?? 0
  const pairs = cmp ? Object.values(cmp.sides).flatMap((s) => s.grid.flat()) : []
  const above = pairs.filter((v) => v >= line).length
  const a = cmp ? bestOf(cmp.a.captures, eye) : undefined
  const b = cmp ? bestOf(cmp.b.captures, eye) : undefined
  const eyeName = eye === 'right' ? 'Right eye' : 'Left eye'

  const card = (who: 'a' | 'b', c: Capture | undefined, title: string) => (
    <div className={`cp-eye ${who}`}>
      <div className="cp-eye-head"><strong>{title}</strong><span className="hint">{eyeName}</span></div>
      <div className="cp-pic">
        {c ? (
          <>
            <img src={c.image} alt={`${title}, ${eyeName.toLowerCase()}`} />
            {c.iris && <img className="cp-inset" src={c.iris} alt={`${title}, iris map`} />}
          </>
        ) : <span className="hint">No picture of this eye</span>}
      </div>
    </div>
  )

  const check = (ok: boolean, text: string) => <li><span className={ok ? 'ok' : 'warn'}>{ok ? '\u2713' : '!'}</span> {text}</li>

  return (
    <section className="panel cp-panel" aria-label="Comparison">
      <div className="panel-head">
        <h2><SwapIcon size={18} />Comparison</h2>
        <div className="seg-row cp-eye-pick" role="group" aria-label="Eye">
          <button type="button" className={eye === 'right' ? 'on' : ''} aria-pressed={eye === 'right'} onClick={() => setEye('right')}>Right</button>
          <button type="button" className={eye === 'left' ? 'on' : ''} aria-pressed={eye === 'left'} onClick={() => setEye('left')}>Left</button>
        </div>
      </div>
      <div className="seg-row" role="tablist" aria-label="Comparison view">
        {TABS.map(([key, label]) => (
          <button key={key} type="button" role="tab" aria-selected={tab === key} className={tab === key ? 'on' : ''} onClick={() => setTab(key)}>{label}</button>
        ))}
      </div>

      {error && <p className="error">{error}</p>}
      {!cmp ? (
        <p className="hint">{loading ? 'Comparing' : 'Pick A, search, and click a match to compare it here.'}</p>
      ) : tab === 'iris' ? (
        <>
          <div className="cp-eyes">
            {card('a', a, `Target A (${aLabel})`)}
            {card('b', b, `Match: ${bLabel}`)}
          </div>
          <div className="cp-score">
            <div className="cp-big">
              <span className="hint">Match score</span>
              <strong className={cmp.matched ? 'tone-good' : 'tone-none'}>{cmp.score !== null ? cmp.score.toFixed(2) : '-'}</strong>
              <span className={`ml-badge ${cmp.matched ? 'tone-good' : 'tone-none'}`}>{cmp.matched ? 'Same person' : 'Different person'}</span>
              <span className="hint">line {line.toFixed(2)}</span>
            </div>
            <div className="cp-bars">
              {(['right', 'left'] as const).map((s) => {
                const v = cmp.sides[s]?.score
                return (
                  <div key={s} className="cp-row">
                    <span>{s === 'right' ? 'Right eye' : 'Left eye'}</span>
                    <span className="ml-bar"><span className={v !== undefined && v >= line ? 'fill-good' : 'fill-none'} style={{ width: `${clamp(v ?? 0) * 100}%` }} /></span>
                    <span className="mono">{v !== undefined ? v.toFixed(2) : '-'}</span>
                  </div>
                )
              })}
              <div className="cp-row">
                <span>Pairs above line</span>
                <span className="ml-bar"><span className="fill-accent" style={{ width: `${pairs.length ? (above / pairs.length) * 100 : 0}%` }} /></span>
                <span className="mono">{above}/{pairs.length}</span>
              </div>
            </div>
          </div>
          <div className="cp-check">
            {a?.iris ? <img src={a.iris} alt="A iris map" /> : <span className="cp-round" />}
            {b?.iris ? <img src={b.iris} alt="B iris map" /> : <span className="cp-round" />}
            <ul>
              <li><strong>Iris check, {eyeName.toLowerCase()}</strong></li>
              {check(!!a?.iris && !!b?.iris, 'Iris found by At-UNet on both')}
              {check(!!a?.iris_px && !!b?.iris_px, `Iris ${a?.iris_px ?? '-'} px and ${b?.iris_px ?? '-'} px`)}
              {check(!!a?.sharpness && !!b?.sharpness, `Sharpness ${a?.sharpness ?? '-'} and ${b?.sharpness ?? '-'}`)}
              {check(GOOD_GRADES.includes(a?.grade ?? '') && GOOD_GRADES.includes(b?.grade ?? ''), `Quality ${a?.grade ?? '-'} and ${b?.grade ?? '-'}`)}
            </ul>
          </div>
        </>
      ) : tab === 'grid' ? (
        <div className="cp-grids">
          {(['right', 'left'] as const).map((s) => (
            <div key={s} className="cp-grid">
              <strong className={`eye-name ${s}`}>{s === 'right' ? 'Right eye' : 'Left eye'}</strong>
              {cmp.sides[s] ? <ScoreGrid grid={cmp.sides[s].grid} line={line} /> : <p className="hint">Only one of the two has this eye.</p>}
            </div>
          ))}
        </div>
      ) : (
        <div className="cp-summary">
          <p>
            <strong>{aLabel}</strong> against <strong>{bLabel}</strong>: combined score <strong className="mono">{cmp.score !== null ? cmp.score.toFixed(2) : '-'}</strong>,
            {' '}{cmp.matched ? 'above' : 'below'} the match line of {line.toFixed(2)}, so ARGUS calls them the <strong>{cmp.matched ? 'same person' : 'different people'}</strong>.
          </p>
          <p>
            {(['right', 'left'] as const).filter((s) => cmp.sides[s]).map((s) => `${s === 'right' ? 'Right' : 'Left'} eye ${cmp.sides[s].score.toFixed(2)}`).join(', ')}.
            {' '}{above} of {pairs.length} picture pairs are above the line.
          </p>
          <p className="hint">
            A: {cmp.a.code}, {cmp.a.title}{cmp.a.location ? `, ${cmp.a.location}` : ''}. B: {cmp.b.code}, {cmp.b.title}{cmp.b.location ? `, ${cmp.b.location}` : ''}.
          </p>
        </div>
      )}
    </section>
  )
}