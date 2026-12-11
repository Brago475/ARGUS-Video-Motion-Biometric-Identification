import { useState } from 'react'
import type { Capture, Comparison } from '../api'
import { clamp } from '../utils/compare'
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

type Tab = 'iris' | 'grid' | 'summary'
type Eye = 'right' | 'left'
type Sourced = Capture & { iris_source?: string }

const TABS: [Tab, string][] = [['iris', 'Iris detail'], ['grid', 'Picture by picture'], ['summary', 'Summary']]
const GOOD_GRADES = ['high', 'medium']
const SIDES: Eye[] = ['right', 'left']
const eyeName = (e: Eye) => (e === 'right' ? 'Right eye' : 'Left eye')

/** Where a kept picture's iris came from; pictures saved before 1.4.0 used At-UNet. */
const irisSource = (c?: Capture) => ((c as Sourced | undefined)?.iris_source === 'face mesh' ? 'Face Mesh' : 'At-UNet')

/** A against B: the chosen eye up close, the score, a side by side strip, and the iris checks. */
export default function ComparisonPanel({ cmp, loading, error, aLabel, bLabel, aFace, bFace }: Props) {
  const [tab, setTab] = useState<Tab>('iris')
  const [eye, setEye] = useState<Eye>('right')

  const line = cmp?.match_line ?? 0
  const pairs = cmp ? Object.values(cmp.sides).flatMap((s) => s.grid.flat()) : []
  const above = pairs.filter((v) => v >= line).length
  const undecided = cmp?.decidable === false
  const call = undecided ? 'Not enough eye detail' : cmp?.matched ? 'Same person' : 'Different person'
  const sizes = cmp?.iris_px ? `Irises ${cmp.iris_px.a} px and ${cmp.iris_px.b} px; ${cmp.decide_px ?? 10} px needed to decide.` : ''
  const a = cmp ? bestOf(cmp.a.captures, eye) : undefined
  const b = cmp ? bestOf(cmp.b.captures, eye) : undefined
  const sa = irisSource(a)
  const sb = irisSource(b)
  const found = sa === sb ? `Iris found by ${sa} on both` : `Iris found by ${sa} (A) and ${sb} (B)`

  const card = (who: 'a' | 'b', c: Capture | undefined, title: string) => (
    <div className={`cp-eye ${who}`}>
      <div className="cp-eye-head"><strong>{title}</strong><span className="hint">{eyeName(eye)}</span></div>
      <div className="cp-pic">
        {c ? (
          <>
            <img src={c.image} alt={`${title}, ${eyeName(eye).toLowerCase()}`} />
            {c.iris && <img className="cp-inset" src={c.iris} alt={`${title}, iris map`} />}
          </>
        ) : <span className="hint">No picture of this eye</span>}
      </div>
    </div>
  )

  const thumb = (src: string | undefined, alt: string) =>
    src ? <img className="st-thumb" src={src} alt={alt} /> : <span className="st-thumb st-empty hint">-</span>

  const check = (ok: boolean, text: string) => <li><span className={ok ? 'ok' : 'warn'}>{ok ? '\u2713' : '!'}</span> {text}</li>

  return (
    <section className="panel cp-panel" aria-label="Comparison">
      <div className="panel-head">
        <h2><SwapIcon size={18} />Comparison</h2>
        <div className="seg-row" role="tablist" aria-label="Comparison view">
          {TABS.map(([key, label]) => (
            <button key={key} type="button" role="tab" aria-selected={tab === key} className={tab === key ? 'on' : ''} onClick={() => setTab(key)}>{label}</button>
          ))}
        </div>
      </div>

      {error && <p className="error">{error}</p>}
      {!cmp ? (
        <p className="hint">{loading ? 'Comparing' : 'Pick A and B to compare them here.'}</p>
      ) : tab === 'iris' ? (
        <>
          <div className="cp-eye-switch">
            <span className="hint">Eye</span>
            <div className="seg-row" role="group" aria-label="Eye">
              {SIDES.map((s) => (
                <button key={s} type="button" className={eye === s ? 'on' : ''} aria-pressed={eye === s} onClick={() => setEye(s)}>{s === 'right' ? 'Right' : 'Left'}</button>
              ))}
            </div>
          </div>
          <div className="cp-eyes">
            {card('a', a, `A, current: ${aLabel}`)}
            {card('b', b, `B, comparison: ${bLabel}`)}
          </div>

          <div className="cp-score">
            <div className="cp-big">
              <span className="hint">Match score</span>
              <strong className={cmp.matched ? 'tone-good' : 'tone-none'}>{cmp.score !== null ? cmp.score.toFixed(2) : '-'}</strong>
              <span className={`ml-badge ${cmp.matched ? 'tone-good' : 'tone-none'}`}>{call}</span>
              {undecided && <span className="hint">{sizes}</span>}
            </div>
            <div className="cp-bars">
              {SIDES.map((s) => {
                const v = cmp.sides[s]?.score
                return (
                  <div key={s} className="cp-row">
                    <span>{eyeName(s)}</span>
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
              <span className="hint">Match line {line.toFixed(2)}</span>
            </div>
          </div>

          <div className="cp-strip">
            <strong className="cp-strip-title">Side by side</strong>
            <div className="st-row">
              <span className="st-who a">A, {aLabel}</span>
              {thumb(aFace, 'Face of A')}
              {thumb(bestOf(cmp.a.captures, 'right')?.image, 'A right eye')}
              {thumb(bestOf(cmp.a.captures, 'left')?.image, 'A left eye')}
            </div>
            <div className="st-row st-scores">
              <span />
              <span className="hint">Face, not scored</span>
              {SIDES.map((s) => {
                const v = cmp.sides[s]?.score
                return <strong key={s} className={`mono ${v !== undefined && v >= line ? 'tone-good' : 'tone-none'}`}>{v !== undefined ? v.toFixed(2) : '-'}</strong>
              })}
            </div>
            <div className="st-row">
              <span className="st-who b">B, {bLabel}</span>
              {thumb(bFace, 'Face of B')}
              {thumb(bestOf(cmp.b.captures, 'right')?.image, 'B right eye')}
              {thumb(bestOf(cmp.b.captures, 'left')?.image, 'B left eye')}
            </div>
          </div>

          <div className="cp-check">
            {a?.iris ? <img src={a.iris} alt="A iris map" /> : <span className="cp-round" />}
            {b?.iris ? <img src={b.iris} alt="B iris map" /> : <span className="cp-round" />}
            <ul>
              <li><strong>Iris check, {eyeName(eye).toLowerCase()}</strong></li>
              {check(!!a?.iris && !!b?.iris, found)}
              {check(!!a?.iris_px && !!b?.iris_px, `Iris ${a?.iris_px ?? '-'} px and ${b?.iris_px ?? '-'} px`)}
              {check(!!a?.sharpness && !!b?.sharpness, `Sharpness ${a?.sharpness ?? '-'} and ${b?.sharpness ?? '-'}`)}
              {check(GOOD_GRADES.includes(a?.grade ?? '') && GOOD_GRADES.includes(b?.grade ?? ''), `Quality ${a?.grade ?? '-'} and ${b?.grade ?? '-'}`)}
            </ul>
          </div>
        </>
      ) : tab === 'grid' ? (
        <div className="cp-grids">
          {SIDES.map((s) => (
            <div key={s} className="cp-grid">
              <strong className={`eye-name ${s}`}>{eyeName(s)}</strong>
              {cmp.sides[s] ? <ScoreGrid grid={cmp.sides[s].grid} line={line} /> : <p className="hint">Only one of the two has this eye.</p>}
            </div>
          ))}
        </div>
      ) : (
        <div className="cp-summary">
          {undecided ? (
            <p>
              <strong>A ({aLabel})</strong> against <strong>B ({bLabel})</strong>: combined score{' '}
              <strong className="mono">{cmp.score !== null ? cmp.score.toFixed(2) : '-'}</strong>, but the eyes are too small for the
              score to mean same or different. {sizes}
            </p>
          ) : (
            <p>
              <strong>A ({aLabel})</strong> against <strong>B ({bLabel})</strong>: combined score{' '}
              <strong className="mono">{cmp.score !== null ? cmp.score.toFixed(2) : '-'}</strong>, {cmp.matched ? 'above' : 'below'} the
              match line of {line.toFixed(2)}, so ARGUS calls them the <strong>{cmp.matched ? 'same person' : 'different people'}</strong>.
            </p>
          )}
          <p>
            {SIDES.filter((s) => cmp.sides[s]).map((s) => `${s === 'right' ? 'Right' : 'Left'} eye ${cmp.sides[s].score.toFixed(2)}`).join(', ')}.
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